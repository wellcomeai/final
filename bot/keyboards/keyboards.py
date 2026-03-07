from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from config.settings import settings


def main_menu_kb() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="💘 Заказать звонок", callback_data="start_order")],
        [
            InlineKeyboardButton(text="❓ Как это работает", callback_data="how_it_works"),
            InlineKeyboardButton(text="📞 Поддержка", callback_data="support"),
        ],
    ])


def category_kb() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="💘 Девушке / Жене", callback_data="category:girlfriend")],
        [InlineKeyboardButton(text="👩 Маме", callback_data="category:mom")],
        [InlineKeyboardButton(text="👩‍💼 Коллеге", callback_data="category:colleague")],
    ])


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


def after_call_kb() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="💘 Заказать ещё звонок", callback_data="start_order")],
        [InlineKeyboardButton(text="🏠 Главное меню", callback_data="main_menu")],
    ])
