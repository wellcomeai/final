import logging

from aiogram import F, Router
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.types import Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot.keyboards.keyboards import main_menu_kb
from config.settings import settings
from database.managers.user_manager import get_or_create_user

logger = logging.getLogger(__name__)

router = Router()

START_TEXT = (
    "💝 Добро пожаловать в LoveCall!\n\n"
    "Подарите своей любимой незабываемый момент — \n"
    "персональный AI-звонок с тёплыми словами именно для неё.\n\n"
    "🎙 Живой голос, красивые слова, ваши пожелания\n"
    "⚡️ Звонок через 1-2 минуты после оплаты\n"
    "📝 Получите запись и транскрипт\n\n"
    f"💫 Стоимость: {int(settings.CALL_PRICE_RUB)}₽ за звонок"
)

HOW_IT_WORKS_TEXT = (
    "🔮 Как работает LoveCall:\n\n"
    "1️⃣ Вы пишете имя и что хотите передать\n"
    "2️⃣ Вводите номер телефона\n"
    f"3️⃣ Оплачиваете {int(settings.CALL_PRICE_RUB)}₽\n"
    "4️⃣ AI звонит и красиво говорит ваши слова\n"
    "5️⃣ Вы получаете запись звонка\n\n"
    "❤️ Идеально для:\n"
    "• Признаний в любви\n"
    "• Поздравлений с днём рождения\n"
    "• Утренних сюрпризов\n"
    '• "Просто так, потому что думаю о тебе"'
)


@router.message(CommandStart())
async def cmd_start(message: Message, session: AsyncSession, state: FSMContext) -> None:
    await state.clear()
    await get_or_create_user(
        session,
        telegram_id=message.from_user.id,
        username=message.from_user.username,
        full_name=message.from_user.full_name,
    )
    await message.answer(START_TEXT, reply_markup=main_menu_kb())


@router.message(F.text == "❓ Как это работает")
async def how_it_works(message: Message) -> None:
    await message.answer(HOW_IT_WORKS_TEXT)


@router.message(F.text.in_({"🏠 Главное меню"}))
async def go_main_menu(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer("Главное меню", reply_markup=main_menu_kb())
