from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)

from config.settings import settings


def main_menu_kb() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="💘 Заказать звонок")],
            [
                KeyboardButton(text="❓ Как это работает"),
                KeyboardButton(text="📞 Поддержка"),
            ],
        ],
        resize_keyboard=True,
    )


def confirm_order_kb() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=f"✅ Оплатить {int(settings.CALL_PRICE_RUB)}₽", callback_data="pay")],
            [
                InlineKeyboardButton(text="✏️ Изменить данные", callback_data="edit_order"),
                InlineKeyboardButton(text="❌ Отмена", callback_data="cancel_order"),
            ],
        ]
    )


def payment_link_kb(url: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="💳 Перейти к оплате", url=url)],
        ]
    )


def no_answer_kb(order_id: int, attempt: int) -> InlineKeyboardMarkup:
    buttons = []
    if attempt < 3:
        buttons.append(
            [InlineKeyboardButton(text="🔄 Повторить звонок", callback_data=f"retry_call:{order_id}")]
        )
    buttons.append(
        [InlineKeyboardButton(text="📞 Написать в поддержку", url=f"https://t.me/{settings.SUPPORT_USERNAME}")]
    )
    return InlineKeyboardMarkup(inline_keyboard=buttons)


def support_only_kb() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="📞 Написать в поддержку", url=f"https://t.me/{settings.SUPPORT_USERNAME}")]
        ]
    )


def after_call_kb() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="💘 Заказать ещё звонок")],
            [KeyboardButton(text="🏠 Главное меню")],
        ],
        resize_keyboard=True,
    )
