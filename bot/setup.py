from aiogram import Bot, Dispatcher
from aiogram.fsm.storage.memory import MemoryStorage

from bot.handlers import call_result, order, payment, start, support
from bot.middlewares.db_middleware import DbSessionMiddleware
from config.settings import settings


def create_bot() -> Bot:
    return Bot(token=settings.BOT_TOKEN)


def create_dispatcher() -> Dispatcher:
    dp = Dispatcher(storage=MemoryStorage())

    # Register middleware
    dp.message.middleware(DbSessionMiddleware())
    dp.callback_query.middleware(DbSessionMiddleware())

    # Register routers
    dp.include_router(start.router)
    dp.include_router(order.router)
    dp.include_router(call_result.router)
    dp.include_router(payment.router)
    dp.include_router(support.router)

    return dp
