import logging
import re

from aiogram import F, Router
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot.keyboards.keyboards import category_kb, confirm_order_kb, main_menu_kb, payment_link_kb
from bot.states.order_states import OrderStates
from config.settings import settings
from database.managers.order_manager import create_order
from database.managers.payment_manager import create_payment
from database.managers.user_manager import get_or_create_user
from services.robokassa_service import generate_payment_url

logger = logging.getLogger(__name__)

router = Router()

PHONE_REGEX = re.compile(r"^\+7\d{10}$")

CATEGORY_LABELS = {
    "girlfriend": "девушке / жене",
    "mom": "маме",
    "colleague": "коллеге",
}

CATEGORY_NAME_PROMPTS = {
    "girlfriend": "💝 Как зовут вашу любимую?\n\nВведите имя — ассистент обратится именно так.",
    "mom": "👩 Как зовут вашу маму?\n\nВведите имя — ассистент обратится именно так.",
    "colleague": "👩‍💼 Как зовут вашу коллегу?\n\nВведите имя — ассистент обратится именно так.",
}

CATEGORY_MESSAGE_PROMPTS = {
    "girlfriend": (
        "✍️ Что передать {name}?\n\n"
        "Напишите от кого и что хотите сказать.\n\n"
        "Пример:\n"
        "«От Антона. Аня, ты самая красивая. Помню как мы познакомились "
        "на том вечере, ты была в красном платье. Я каждый день радуюсь "
        "что ты рядом, люблю тебя»\n\n"
        "Чем больше деталей — тем теплее звонок 💝"
    ),
    "mom": (
        "✍️ Что передать {name}?\n\n"
        "Напишите от кого и что хотите сказать.\n\n"
        "Пример:\n"
        "«От сына Кирилла. Мама, ты столько всего для меня сделала. "
        "Я редко говорю это вслух, но я очень тебя люблю и ценю. "
        "С 8 марта!»\n\n"
        "Чем больше деталей — тем теплее звонок 💝"
    ),
    "colleague": (
        "✍️ Что передать {name}?\n\n"
        "Напишите от кого и что хотите сказать.\n\n"
        "Пример:\n"
        "«От коллег отдела маркетинга. Лена, с 8 марта! "
        "Ты настоящее украшение нашей команды, без тебя офис был бы "
        "гораздо серее. Желаем счастья и улыбок!»\n\n"
        "Чем больше деталей — тем теплее звонок 💝"
    ),
}


@router.callback_query(F.data == "start_order")
async def start_order(callback: CallbackQuery, state: FSMContext) -> None:
    await callback.answer()
    await state.clear()
    await state.set_state(OrderStates.waiting_category)
    await callback.message.answer(
        "👩 Кому хотите подарить звонок?",
        reply_markup=category_kb(),
    )


@router.callback_query(F.data.startswith("category:"))
async def process_category(callback: CallbackQuery, state: FSMContext) -> None:
    category = callback.data.split(":")[1]
    if category not in CATEGORY_LABELS:
        await callback.answer("Неверная категория")
        return
    await callback.answer()
    await state.update_data(recipient_category=category)
    await state.set_state(OrderStates.waiting_name)
    await callback.message.answer(CATEGORY_NAME_PROMPTS[category])


@router.message(OrderStates.waiting_name)
async def process_name(message: Message, state: FSMContext) -> None:
    name = message.text.strip()
    if not name or len(name) > 100:
        await message.answer("Пожалуйста, введите корректное имя (до 100 символов).")
        return
    await state.update_data(recipient_name=name)
    await state.set_state(OrderStates.waiting_message)

    data = await state.get_data()
    category = data.get("recipient_category", "girlfriend")
    prompt = CATEGORY_MESSAGE_PROMPTS[category].format(name=name)
    await message.answer(prompt)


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
        f"👩 Кому: {CATEGORY_LABELS[data['recipient_category']]}\n"
        f"📛 Имя: {data['recipient_name']}\n"
        f"📱 Телефон: {phone}\n"
        f"💬 Пожелания: {task_preview}\n\n"
        f"📞 Звонок поступит с номера: {settings.VOICYFY_CALLER_PHONE}\n"
        "💡 Для усиления эффекта сохраните этот номер как контакт "
        "«Поздравление с 8 марта 🌷»\n\n"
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
        recipient_category=data.get("recipient_category", "girlfriend"),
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
    await state.set_state(OrderStates.waiting_category)
    await callback.message.answer(
        "✏️ Давайте начнём заново.\n\n👩 Кому хотите подарить звонок?",
        reply_markup=category_kb(),
    )


@router.callback_query(F.data == "cancel_order")
async def cancel_order(callback: CallbackQuery, state: FSMContext) -> None:
    await callback.answer("Заказ отменён")
    await state.clear()
    await callback.message.answer("Заказ отменён.", reply_markup=main_menu_kb())
