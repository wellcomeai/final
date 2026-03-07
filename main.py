import asyncio
import json
import logging
import os

import uvicorn
from aiogram import Bot
from aiogram.types import Update
from starlette.requests import Request
from starlette.responses import Response as StarletteResponse

from bot.setup import create_bot, create_dispatcher
from config.settings import settings
from database.base import init_db
from services.call_polling_service import run_call_polling_loop
from web.app import create_fastapi_app
from web.routes.robokassa import set_bot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def main() -> None:
    logger.info("Starting LoveCall Bot...")

    # 1. Init database
    await init_db()

    # 2. Init bot & dispatcher
    bot = create_bot()
    dp = create_dispatcher()

    # 3. Set webhook
    webhook_url = f"{settings.WEBHOOK_HOST}/webhook"
    await bot.set_webhook(webhook_url)
    logger.info("Webhook set to %s", webhook_url)

    # 4. Create FastAPI app
    app = create_fastapi_app()
    set_bot(bot)

    # Add aiogram webhook handler
    @app.post("/webhook")
    async def telegram_webhook(request: Request) -> StarletteResponse:
        body = await request.body()
        update = Update.model_validate(json.loads(body))
        await dp.feed_update(bot=bot, update=update)
        return StarletteResponse(content="ok")

    # 5. Start polling service
    asyncio.create_task(run_call_polling_loop(bot))
    logger.info("Call polling service started")

    # 6. Run uvicorn
    port = int(os.getenv("PORT", settings.PORT))
    config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="info")
    server = uvicorn.Server(config)

    logger.info("Starting server on port %s", port)
    await server.serve()

    # Cleanup
    await bot.delete_webhook()
    await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
