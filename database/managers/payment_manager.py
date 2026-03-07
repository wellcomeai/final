import logging
import time
from datetime import datetime
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database.models import Payment

logger = logging.getLogger(__name__)

# Offset to avoid collisions with old InvIds registered in Robokassa
_INV_ID_OFFSET = 100_000


async def create_payment(
    session: AsyncSession,
    user_id: int,
    amount_rub: float,
) -> Payment:
    payment = Payment(
        user_id=user_id,
        amount_rub=amount_rub,
        status="pending",
    )
    session.add(payment)
    await session.commit()
    await session.refresh(payment)

    # Generate unique inv_id that won't collide with previously used ones
    payment.robokassa_inv_id = _INV_ID_OFFSET + payment.id
    await session.commit()
    await session.refresh(payment)

    logger.info("Created payment id=%s, inv_id=%s", payment.id, payment.robokassa_inv_id)
    return payment


async def get_payment_by_inv_id(session: AsyncSession, inv_id: int) -> Optional[Payment]:
    result = await session.execute(
        select(Payment).where(Payment.robokassa_inv_id == inv_id)
    )
    return result.scalar_one_or_none()


async def mark_payment_paid(session: AsyncSession, payment: Payment) -> Payment:
    payment.status = "paid"
    payment.paid_at = datetime.utcnow()
    await session.commit()
    await session.refresh(payment)
    logger.info("Payment id=%s marked as paid", payment.id)
    return payment
