from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Telegram
    BOT_TOKEN: str
    WEBHOOK_HOST: str

    # Database
    DATABASE_URL: str

    # Robokassa
    ROBOKASSA_LOGIN: str
    ROBOKASSA_PASSWORD1: str
    ROBOKASSA_PASSWORD2: str
    ROBOKASSA_PAYMENT_AMOUNT: float = 99.0
    ROBOKASSA_TEST_MODE: bool = False
    ROBOKASSA_WEBHOOK_URL: str = ""

    # Voicyfy
    VOICYFY_ASSISTANT_ID: str
    VOICYFY_CALLER_PHONE: str

    # App
    SUPPORT_USERNAME: str = "well_sh"
    CALL_PRICE_RUB: float = 99.0
    MAX_RETRY_ATTEMPTS: int = 3

    # Port
    PORT: int = 8000

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
