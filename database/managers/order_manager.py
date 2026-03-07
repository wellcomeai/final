import logging
from datetime import datetime
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database.models import Order

logger = logging.getLogger(__name__)


async def create_order(
    session: AsyncSession,
    user_id: int,
    recipient_name: str,
    recipient_phone: str,
    call_task: str,
    payment_id: int,
    recipient_category: str = "girlfriend",
) -> Order:
    order = Order(
        user_id=user_id,
        recipient_name=recipient_name,
        recipient_phone=recipient_phone,
        call_task=call_task,
        payment_id=payment_id,
        recipient_category=recipient_category,
        status="pending_payment",
    )
    session.add(order)
    await session.commit()
    await session.refresh(order)
    logger.info("Created order id=%s for user_id=%s", order.id, user_id)
    return order


async def get_order_by_id(session: AsyncSession, order_id: int) -> Optional[Order]:
    result = await session.execute(select(Order).where(Order.id == order_id))
    return result.scalar_one_or_none()


async def get_order_by_payment_id(session: AsyncSession, payment_id: int) -> Optional[Order]:
    result = await session.execute(select(Order).where(Order.payment_id == payment_id))
    return result.scalar_one_or_none()


async def get_orders_for_polling(session: AsyncSession) -> list[Order]:
    now = datetime.utcnow()
    result = await session.execute(
        select(Order).where(
            Order.status == "calling",
            Order.next_poll_at <= now,
        )
    )
    return list(result.scalars().all())


async def update_order(session: AsyncSession, order: Order, **kwargs) -> Order:
    for key, value in kwargs.items():
        setattr(order, key, value)
    order.updated_at = datetime.utcnow()
    await session.commit()
    await session.refresh(order)
    return order
