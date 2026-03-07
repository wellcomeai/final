import logging
import re

from aiogram import F, Router
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot.keyboards.keyboards import confirm_order_kb, main_menu_kb, payment_link_kb
from bot.states.order_states import OrderStates
from config.settings import settings
from database.managers.order_manager import create_order
from database.managers.payment_manager import create_payment
from database.managers.user_manager import get_or_create_user
from services.robokassa_service import generate_payment_url

logger = logging.getLogger(__name__)

router = Router()

PHONE_REGEX = re.compile(r"^\+7\d{10}$")


@router.message(F.text.in_({"💘 Заказать звонок", "💘 Заказать ещё звонок"}))
async def start_order(message: Message, state: FSMContext) -> None:
    await state.clear()
    await state.set_state(OrderStates.waiting_name)
    await message.answer(
        "💝 Как зовут вашу любимую?\n\n"
        "Введите имя — ассистент обратится к ней именно так."
    )


@router.message(OrderStates.waiting_name)
async def process_name(message: Message, state: FSMContext) -> None:
    name = message.text.strip()
    if not name or len(name) > 100:
        await message.answer("Пожалуйста, введите корректное имя (до 100 символов).")
        return
    await state.update_data(recipient_name=name)
    await state.set_state(OrderStates.waiting_message)
    await message.answer(
        f"✍️ Что передать {name}?\n\n"
        "Напишите всё что хотите:\n"
        "• Слова любви\n"
        "• Общие воспоминания\n"
        "• Пожелания\n"
        "• Любые детали о ней\n\n"
        "Чем больше деталей — тем теплее получится звонок 💝"
    )


@router.message(OrderStates.waiting_message)
async def process_message(message: Message, state: FSMContext) -> None:
    text = message.text.strip()
    if not text or len(text) < 5:
        await message.answer("Пожалуйста, напишите хотя бы несколько слов.")
        return
    data = await state.get_data()
    name = data["recipient_name"]
    await state.update_data(call_task=text)
    await state.set_state(OrderStates.waiting_phone)
    await message.answer(
        f"📱 Введите номер телефона {name}\n\n"
        "Формат: +79161234567"
    )


@router.message(OrderStates.waiting_phone)
async def process_phone(message: Message, state: FSMContext) -> None:
    phone = message.text.strip()
    if not PHONE_REGEX.match(phone):
        await message.answer(
            "❌ Неверный формат номера.\n\n"
            "Введите номер в формате: +79161234567"
        )
        return
    await state.update_data(recipient_phone=phone)
    await state.set_state(OrderStates.confirm)

    data = await state.get_data()
    task_preview = data["call_task"][:100]
    if len(data["call_task"]) > 100:
        task_preview += "..."

    await message.answer(
        "💌 Проверьте данные:\n\n"
        f"👤 Имя: {data['recipient_name']}\n"
        f"📱 Телефон: {phone}\n"
        f"💬 Пожелания: {task_preview}\n\n"
        f"Стоимость: {int(settings.CALL_PRICE_RUB)}₽\n\n"
        "Всё верно?",
        reply_markup=confirm_order_kb(),
    )


@router.callback_query(F.data == "pay")
async def process_pay(callback: CallbackQuery, state: FSMContext, session: AsyncSession) -> None:
    current_state = await state.get_state()
    if current_state != OrderStates.confirm.state:
        await callback.answer("Сначала заполните данные заказа.")
        return

    data = await state.get_data()
    await callback.answer()

    user = await get_or_create_user(
        session,
        telegram_id=callback.from_user.id,
        username=callback.from_user.username,
        full_name=callback.from_user.full_name,
    )

    # Create payment
    payment = await create_payment(session, user_id=user.id, amount_rub=settings.CALL_PRICE_RUB)

    # Create order
    order = await create_order(
        session,
        user_id=user.id,
        recipient_name=data["recipient_name"],
        recipient_phone=data["recipient_phone"],
        call_task=data["call_task"],
        payment_id=payment.id,
    )

    # Link payment to order
    payment.order_id = order.id
    await session.commit()

    # Generate Robokassa URL
    url = generate_payment_url(
        inv_id=payment.robokassa_inv_id,
        amount=settings.CALL_PRICE_RUB,
        description=f"LoveCall звонок для {data['recipient_name']}",
    )

    await state.clear()
    await callback.message.answer(
        "💳 Для оплаты перейдите по ссылке ниже.\n\n"
        f"Сумма: {int(settings.CALL_PRICE_RUB)}₽",
        reply_markup=payment_link_kb(url),
    )
    logger.info("Payment URL sent for order_id=%s, inv_id=%s", order.id, payment.robokassa_inv_id)


@router.callback_query(F.data == "edit_order")
async def edit_order(callback: CallbackQuery, state: FSMContext) -> None:
    await callback.answer()
    await state.set_state(OrderStates.waiting_name)
    await callback.message.answer(
        "✏️ Давайте начнём заново.\n\n"
        "💝 Как зовут вашу любимую?"
    )


@router.callback_query(F.data == "cancel_order")
async def cancel_order(callback: CallbackQuery, state: FSMContext) -> None:
    await callback.answer("Заказ отменён")
    await state.clear()
    await callback.message.answer("Заказ отменён. Возвращаемся в меню.", reply_markup=main_menu_kb())
