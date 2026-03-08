import logging
from datetime import datetime, timedelta

from aiogram import F, Router
from aiogram.types import CallbackQuery
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import settings
from database.managers.order_manager import get_order_by_id, update_order
from services.voicyfy_service import start_call

logger = logging.getLogger(__name__)

router = Router()


@router.callback_query(F.data.startswith("retry_call:"))
async def retry_call_handler(callback: CallbackQuery, session: AsyncSession) -> None:
    order_id = int(callback.data.split(":")[1])
    order = await get_order_by_id(session, order_id)

    if not order:
        await callback.answer("Заказ не найден")
        return

    if order.call_attempt >= 3:
        await callback.answer("Превышен лимит попыток")
        await callback.message.answer(
            "😔 Все 3 попытки исчерпаны.\n\n"
            "Возможно, номер недоступен или занят.\n"
            f"Напишите нам — разберёмся! @{settings.SUPPORT_USERNAME}"
        )
        return

    await callback.answer("Повторяем звонок...")

    # Предупреждение на последней попытке (call_attempt сейчас == 2, станет 3)
    if order.call_attempt == 2:
        await callback.message.answer(
            "⚠️ Это последняя попытка дозвониться.\n\n"
            "Если не получается — предупредите получателя, что поступит звонок-поздравление "
            "с незнакомого номера. Пусть возьмёт трубку и поговорит — это последний шанс!"
        )

    session_id = await start_call(
        recipient_phone=order.recipient_phone,
        recipient_name=order.recipient_name,
        call_task=order.call_task,
        category=order.recipient_category or "girlfriend",
    )

    if session_id:
        await update_order(
            session, order,
            voicyfy_session_id=session_id,
            status="calling",
            call_attempt=order.call_attempt + 1,
            retry_count=0,
            next_poll_at=datetime.utcnow() + timedelta(minutes=3),
        )
        await callback.message.answer(
            f"📞 Повторный звонок {order.recipient_name}...\n\n"
            f"Попытка {order.call_attempt + 1} из 3.\n"
            "⏳ Ожидайте результат через 3-5 минут."
        )
    else:
        await callback.message.answer(
            "❌ Не удалось запустить звонок. Попробуйте позже или обратитесь в поддержку."
        )
