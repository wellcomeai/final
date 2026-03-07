import logging

from aiogram import F, Router
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, Message
from sqlalchemy.ext.asyncio import AsyncSession

from bot.keyboards.keyboards import main_menu_kb
from config.settings import settings
from database.managers.user_manager import get_or_create_user

logger = logging.getLogger(__name__)

router = Router()

EXAMPLE_AUDIO_URL = (
    "https://storage-gw-ru-02.voximplant.com/voximplant-records/2026/03/07/"
    "NmEwMjNiYzZmMzI0N2U2YjY5MzdlNzNkNDg0ZjJkNjUvaHR0cDovL3d3dy1ydS0yNy0yMS52b3"
    "hpbXBsYW50LmNvbTo4MDgwL3JlY29yZHMvMjAyNi8wMy8wNy85ODNDMUZBNjkxMEQzMzVDLjE3"
    "NzI5MTIyMzYuNTgwMDkzMC5tcDM-.mp3?record_id=16857179845"
)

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
    await message.answer("🎧 Послушайте как звучит звонок:")
    await message.answer_audio(audio=EXAMPLE_AUDIO_URL, caption="💘 Пример звонка девушке / жене")
    await message.answer_audio(audio=EXAMPLE_AUDIO_URL, caption="👩 Пример звонка маме")
    await message.answer_audio(audio=EXAMPLE_AUDIO_URL, caption="👩‍💼 Пример звонка коллеге")


@router.callback_query(F.data == "how_it_works")
async def how_it_works_cb(callback: CallbackQuery) -> None:
    await callback.answer()
    await callback.message.answer(HOW_IT_WORKS_TEXT)


@router.callback_query(F.data == "support")
async def support_cb(callback: CallbackQuery) -> None:
    await callback.answer()
    await callback.message.answer(f"📞 По любым вопросам: @{settings.SUPPORT_USERNAME}")


@router.callback_query(F.data == "main_menu")
async def main_menu_cb(callback: CallbackQuery, state: FSMContext) -> None:
    await callback.answer()
    await state.clear()
    await callback.message.answer("Главное меню", reply_markup=main_menu_kb())
