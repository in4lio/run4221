import asyncio
import logging
from dataclasses import replace

from aiogram import Bot
from aiogram.exceptions import TelegramRetryAfter

from run4221.bot.moderator import format_suggestion_card, suggestion_show_keyboard
from run4221.db.repository import acknowledge_suggestion_alert, next_suggestion_alert

logger = logging.getLogger(__name__)


async def send_next_suggestion_alert(bot: Bot, moderator_id: int, *, database_url: str) -> bool:
    suggestion = await asyncio.to_thread(
        next_suggestion_alert, moderator_id, database_url=database_url
    )
    if suggestion is None:
        return False

    # Keep free-form input out of the notification except for a bounded, escaped name.
    name = " ".join(suggestion.event_name.split())[:240]
    card = format_suggestion_card(replace(suggestion, event_name=name))
    await bot.send_message(
        chat_id=moderator_id,
        text=f"🆕 {card}",
        reply_markup=suggestion_show_keyboard(suggestion),
        link_preview_options={"is_disabled": True},
    )
    await asyncio.to_thread(
        acknowledge_suggestion_alert, moderator_id, suggestion.id, database_url=database_url
    )
    return True


async def run_suggestion_alerts(bot: Bot, moderator_id: int, *, database_url: str) -> None:
    """One consumer in the polling bot handles both subscriber and researcher suggestions."""
    logger.info("Started private suggestion alerts")
    while True:
        try:
            sent = await send_next_suggestion_alert(bot, moderator_id, database_url=database_url)
            delay = 1 if sent else 10
        except TelegramRetryAfter as exc:
            delay = max(1, exc.retry_after)
        except Exception as exc:
            logger.warning("Private suggestion alert failed (%s), will retry", type(exc).__name__)
            delay = 60
        await asyncio.sleep(delay)
