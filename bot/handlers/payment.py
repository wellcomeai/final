import logging

from aiogram import Router

logger = logging.getLogger(__name__)

router = Router()

# Payment confirmation is handled via Robokassa webhook (web/routes/robokassa.py).
# This module is kept as a placeholder for any future Telegram-side payment logic.
