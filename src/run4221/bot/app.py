import asyncio
import logging
from contextlib import suppress

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from run4221.agent.review_socket import start_review_socket
from run4221.bot.commands import configure_bot_commands
from run4221.bot.fallback import router as fallback_router
from run4221.bot.moderator import router as moderator_router
from run4221.bot.public import router as public_router
from run4221.bot.suggestion_alerts import run_suggestion_alerts
from run4221.bot.suggestions import router as suggestions_router
from run4221.config import get_settings
from run4221.db.bootstrap import initialize_database
from run4221.db.repository import initialize_suggestion_alerts
from run4221.db.session import require_initialized_database, sqlite_database_path
from run4221.db.suggestion_privacy import minimize_legacy_senders
from run4221.posting.ledger import backfill_public_registrations
from run4221.posting.scheduler import run_channel_publisher_loop


async def main() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if settings.app_env == "production":
        require_initialized_database(settings.database_url)
    initialize_database(
        settings.database_url,
        seed_initial_events=settings.seed_initial_events,
    )
    minimize_legacy_senders(
        database_url=settings.database_url,
        secret=settings.suggestion_quota_secret.get_secret_value(),
        moderator_ids=settings.moderator_ids,
    )

    bot = Bot(
        token=settings.telegram_bot_token.get_secret_value(),
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dispatcher = Dispatcher()
    dispatcher.include_router(public_router)
    dispatcher.include_router(suggestions_router)
    dispatcher.include_router(moderator_router)
    dispatcher.include_router(fallback_router)

    await configure_bot_commands(
        bot, settings.moderator_ids, review_enabled=settings.review_auth_db is not None
    )
    logging.getLogger(__name__).info("Starting %s in polling mode", settings.telegram_bot_username)
    tasks = []
    recipient = settings.suggestion_alert_recipient
    if recipient is not None:
        initialize_suggestion_alerts(recipient, database_url=settings.database_url)
        tasks.append(
            asyncio.create_task(
                run_suggestion_alerts(bot, recipient, database_url=settings.database_url),
                name="private-suggestion-alerts",
            )
        )
    if settings.telegram_channel_posting_enabled:
        backfill_public_registrations(database_url=settings.database_url)
        tasks.append(
            asyncio.create_task(
                run_channel_publisher_loop(
                    bot,
                    database_url=settings.database_url,
                    interval_seconds=settings.telegram_channel_poll_seconds,
                ),
                name="telegram-channel-publisher",
            )
        )
    else:
        logging.getLogger(__name__).info("Telegram channel publishing is disabled")
    review_server = None
    if (
        settings.telegram_channel_posting_enabled
        and settings.review_auth_db
        and len(settings.moderator_ids) == 1
        and (database := sqlite_database_path(settings.database_url)) is not None
    ):
        try:
            review_server = await start_review_socket(settings.review_auth_db, database)
        except (ValueError, OSError):
            logging.getLogger(__name__).error("Direct status moderation unavailable")
    try:
        await dispatcher.start_polling(
            bot,
            allowed_updates=dispatcher.resolve_used_update_types(),
        )
    finally:
        if review_server:
            review_server.close()
            await review_server.wait_closed()
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task


def run() -> None:
    asyncio.run(main())
