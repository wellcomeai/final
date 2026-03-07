import hashlib
import logging
from urllib.parse import urlencode

from config.settings import settings

logger = logging.getLogger(__name__)


def generate_payment_url(inv_id: int, amount: float, description: str) -> str:
    sign_str = f"{settings.ROBOKASSA_LOGIN}:{amount:.2f}:{inv_id}:{settings.ROBOKASSA_PASSWORD1}"
    signature = hashlib.md5(sign_str.encode()).hexdigest()

    base = "https://auth.robokassa.ru/Merchant/Index.aspx"
    params = {
        "MerchantLogin": settings.ROBOKASSA_LOGIN,
        "OutSum": f"{amount:.2f}",
        "InvId": inv_id,
        "Description": description,
        "SignatureValue": signature,
        "IsTest": "1" if settings.ROBOKASSA_TEST_MODE else "0",
        "Culture": "ru",
    }
    url = f"{base}?{urlencode(params)}"
    logger.info("Generated Robokassa URL for inv_id=%s", inv_id)
    return url


def validate_result_signature(out_sum: str, inv_id: str, signature: str) -> bool:
    sign_str = f"{out_sum}:{inv_id}:{settings.ROBOKASSA_PASSWORD2}"
    expected = hashlib.md5(sign_str.encode()).hexdigest().upper()
    return signature.upper() == expected
