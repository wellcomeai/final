from aiogram import F, Router
from aiogram.types import Message

from config.settings import settings

router = Router()


@router.message(F.text == "📞 Поддержка")
async def support_handler(message: Message) -> None:
    await message.answer(
        f"📞 По любым вопросам пишите: @{settings.SUPPORT_USERNAME}\n\n"
        "Мы всегда на связи!"
    )
