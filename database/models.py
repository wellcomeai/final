from datetime import datetime
from typing import Optional

from sqlalchemy import BigInteger, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.base import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    telegram_id: Mapped[int] = mapped_column(BigInteger, unique=True, nullable=False)
    username: Mapped[Optional[str]] = mapped_column(String(255))
    full_name: Mapped[Optional[str]] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)

    orders: Mapped[list["Order"]] = relationship(back_populates="user")
    payments: Mapped[list["Payment"]] = relationship(back_populates="user")


class Payment(Base):
    __tablename__ = "payments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"))
    order_id: Mapped[Optional[int]] = mapped_column(Integer)
    amount_rub: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="pending")
    robokassa_inv_id: Mapped[Optional[int]] = mapped_column(Integer, unique=True)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    paid_at: Mapped[Optional[datetime]] = mapped_column(nullable=True)

    user: Mapped["User"] = relationship(back_populates="payments")

    __table_args__ = (
        Index("idx_payments_robokassa_inv", "robokassa_inv_id"),
    )


class Order(Base):
    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"))

    # Call data (user input)
    recipient_name: Mapped[str] = mapped_column(String(255), nullable=False)
    recipient_phone: Mapped[str] = mapped_column(String(20), nullable=False)
    call_task: Mapped[str] = mapped_column(Text, nullable=False)
    recipient_category: Mapped[Optional[str]] = mapped_column(String(50))

    # Order status
    status: Mapped[str] = mapped_column(String(50), default="pending_payment")

    # Payment
    payment_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("payments.id"))

    # Voicyfy data
    voicyfy_session_id: Mapped[Optional[str]] = mapped_column(String(100))

    # Call result
    call_duration: Mapped[Optional[float]] = mapped_column(Float)
    call_cost: Mapped[Optional[float]] = mapped_column(Float)
    record_url: Mapped[Optional[str]] = mapped_column(Text)
    dialog_json: Mapped[Optional[dict]] = mapped_column(JSONB)

    # Retry logic
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    call_attempt: Mapped[int] = mapped_column(Integer, default=1)
    next_poll_at: Mapped[Optional[datetime]] = mapped_column(nullable=True)

    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=datetime.utcnow, onupdate=datetime.utcnow)

    user: Mapped["User"] = relationship(back_populates="orders")
    payment: Mapped[Optional["Payment"]] = relationship()

    __table_args__ = (
        Index("idx_orders_status", "status"),
        Index("idx_orders_next_poll_at", "next_poll_at"),
        Index("idx_orders_voicyfy_session", "voicyfy_session_id"),
    )
