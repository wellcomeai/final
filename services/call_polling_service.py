import asyncio
import logging
from datetime import datetime, timedelta

from aiogram import Bot

from config.settings import settings
from database.base import async_session
from database.managers.order_manager import get_orders_for_polling, update_order
from database.models import Order
from services.voicyfy_service import get_call_result

logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = 30
INITIAL_POLL_DELAY_MINUTES = 3
RETRY_POLL_DELAY_MINUTES = 2
ERROR_POLL_DELAY_MINUTES = 5
MAX_POLL_RETRIES = 3
MAX_ERROR_RETRIES = 5


def format_dialog(dialog: list) -> str:
    if not dialog:
        return "Транскрипт недоступен"
    lines = []
    for msg in dialog:
        icon = "🤖" if msg.get("role") == "assistant" else "👤"
        text = msg.get("text", "")
        lines.append(f"{icon} {text}")
    return "\n".join(lines)


async def send_call_result(bot: Bot, order: Order) -> None:
    user_telegram_id = None
    async with async_session() as session:
        from sqlalchemy import select
        from database.models import User
        result = await session.execute(
            select(User.telegram_id).where(User.id == order.user_id)
        )
        user_telegram_id = result.scalar_one_or_none()

    if not user_telegram_id:
        logger.error("Cannot find telegram_id for user_id=%s", order.user_id)
        return

    # Send voice recording if available
    if order.record_url:
        try:
            await bot.send_voice(chat_id=user_telegram_id, voice=order.record_url)
        except Exception:
            logger.exception("Failed to send voice recording")

    # Format dialog
    dialog_text = format_dialog(order.dialog_json if order.dialog_json else [])
    duration = int(order.call_duration) if order.call_duration else 0

    text = (
        "✅ Звонок завершён!\n\n"
        f"👤 Звонили: {order.recipient_name}\n"
        f"⏱ Длительность: {duration} сек\n\n"
        f"📝 Диалог:\n{dialog_text}\n\n"
        "💝 Хотите позвонить ещё кому-то?"
    )

    from bot.keyboards.keyboards import after_call_kb
    try:
        await bot.send_message(
            chat_id=user_telegram_id,
            text=text,
            reply_markup=after_call_kb(order.id, order.call_attempt),
        )
    except Exception:
        logger.exception("Failed to send call result message")


async def send_no_answer(bot: Bot, order: Order) -> None:
    user_telegram_id = None
    async with async_session() as session:
        from sqlalchemy import select
        from database.models import User
        result = await session.execute(
            select(User.telegram_id).where(User.id == order.user_id)
        )
        user_telegram_id = result.scalar_one_or_none()

    if not user_telegram_id:
        return

    if order.call_attempt >= 3:
        text = (
            f"😔 Все 3 попытки исчерпаны.\n\n"
            "Возможно, номер недоступен или занят.\n"
            f"Напишите нам — разберёмся! @{settings.SUPPORT_USERNAME}"
        )
        from bot.keyboards.keyboards import support_only_kb
        await bot.send_message(
            chat_id=user_telegram_id,
            text=text,
            reply_markup=support_only_kb(),
        )
    else:
        text = (
            f"📵 К сожалению, {order.recipient_name} не ответила.\n\n"
            f"Попытка {order.call_attempt} из 3.\n\n"
            "Можете попробовать ещё раз."
        )
        from bot.keyboards.keyboards import after_call_kb
        await bot.send_message(
            chat_id=user_telegram_id,
            text=text,
            reply_markup=after_call_kb(order.id, order.call_attempt),
        )


async def process_order(bot: Bot, order: Order) -> None:
    result = await get_call_result(order.voicyfy_session_id)

    async with async_session() as session:
        # Re-fetch order in this session
        from database.managers.order_manager import get_order_by_id
        order = await get_order_by_id(session, order.id)
        if not order:
            return

        if result is None:
            # API error
            order.retry_count += 1
            if order.retry_count > MAX_ERROR_RETRIES:
                await update_order(session, order, status="failed")
                logger.error("Order id=%s failed after %s error retries", order.id, MAX_ERROR_RETRIES)
                return
            await update_order(
                session, order,
                retry_count=order.retry_count,
                next_poll_at=datetime.utcnow() + timedelta(minutes=ERROR_POLL_DELAY_MINUTES),
            )
            return

        call_duration = result.get("call_duration", 0)

        if call_duration and call_duration > 0:
            # Call completed
            await update_order(
                session, order,
                status="completed",
                call_duration=result.get("call_duration"),
                call_cost=result.get("call_cost"),
                record_url=result.get("record_url"),
                dialog_json=result.get("dialog"),
            )
            logger.info("Order id=%s completed, duration=%s", order.id, call_duration)
            await send_call_result(bot, order)
        else:
            # Not finished yet
            order.retry_count += 1
            if order.retry_count > MAX_POLL_RETRIES:
                await update_order(session, order, status="no_answer")
                logger.info("Order id=%s no answer after %s retries", order.id, MAX_POLL_RETRIES)
                await send_no_answer(bot, order)
                return
            await update_order(
                session, order,
                retry_count=order.retry_count,
                next_poll_at=datetime.utcnow() + timedelta(minutes=RETRY_POLL_DELAY_MINUTES),
            )


async def run_call_polling_loop(bot: Bot) -> None:
    logger.info("Call polling loop started")
    while True:
        try:
            async with async_session() as session:
                orders = await get_orders_for_polling(session)

            for order in orders:
                try:
                    await process_order(bot, order)
                except Exception:
                    logger.exception("Error processing order id=%s", order.id)

        except Exception:
            logger.exception("Error in polling loop")

        await asyncio.sleep(POLL_INTERVAL_SECONDS)
