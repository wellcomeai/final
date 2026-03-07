import logging
from datetime import datetime, timedelta

from fastapi import APIRouter, Request, Response

from database.base import async_session
from database.managers.order_manager import get_order_by_payment_id, update_order
from database.managers.payment_manager import get_payment_by_inv_id, mark_payment_paid
from services.robokassa_service import validate_result_signature
from services.voicyfy_service import start_call

logger = logging.getLogger(__name__)

robokassa_router = APIRouter()

# Bot instance will be set from main.py
_bot = None


def set_bot(bot):
    global _bot
    _bot = bot


@robokassa_router.post("/robokassa/webhook")
async def robokassa_webhook(request: Request) -> Response:
    form = await request.form()
    out_sum = str(form.get("OutSum", ""))
    inv_id_str = str(form.get("InvId", ""))
    signature = str(form.get("SignatureValue", ""))

    logger.info("Robokassa webhook: InvId=%s, OutSum=%s", inv_id_str, out_sum)

    # Validate signature
    if not validate_result_signature(out_sum, inv_id_str, signature):
        logger.warning("Invalid Robokassa signature for InvId=%s", inv_id_str)
        return Response(content="bad sign", status_code=400)

    try:
        inv_id = int(inv_id_str)
    except ValueError:
        return Response(content="bad inv_id", status_code=400)

    async with async_session() as session:
        payment = await get_payment_by_inv_id(session, inv_id)
        if not payment:
            logger.warning("Payment not found for InvId=%s", inv_id)
            return Response(content="payment not found", status_code=404)

        # Idempotency check
        if payment.status == "paid":
            logger.info("Payment InvId=%s already processed", inv_id)
            return Response(content=f"OK{inv_id}")

        # Mark payment as paid
        await mark_payment_paid(session, payment)

        # Find and update order
        order = await get_order_by_payment_id(session, payment.id)
        if not order:
            logger.error("Order not found for payment_id=%s", payment.id)
            return Response(content=f"OK{inv_id}")

        await update_order(session, order, status="paid")

        # Start call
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
                next_poll_at=datetime.utcnow() + timedelta(minutes=3),
            )
            logger.info("Call started for order_id=%s, session_id=%s", order.id, session_id)

            # Notify user
            if _bot:
                from sqlalchemy import select
                from database.models import User
                result = await session.execute(
                    select(User.telegram_id).where(User.id == order.user_id)
                )
                telegram_id = result.scalar_one_or_none()
                if telegram_id:
                    try:
                        await _bot.send_message(
                            chat_id=telegram_id,
                            text=(
                                "✅ Оплата получена! Звонок запускается...\n\n"
                                f"📞 Звоним {order.recipient_name} на номер {order.recipient_phone}\n\n"
                                "⏳ Через 3-5 минут вы получите:\n"
                                "• 🎙 Запись звонка\n"
                                "• 📝 Транскрипт диалога"
                            ),
                        )
                    except Exception:
                        logger.exception("Failed to notify user about call start")
        else:
            # Voicyfy unavailable — will retry via polling
            logger.warning("Failed to start call for order_id=%s, will retry", order.id)
            await update_order(
                session, order,
                next_poll_at=datetime.utcnow() + timedelta(minutes=1),
                status="paid",
            )

    return Response(content=f"OK{inv_id}")
