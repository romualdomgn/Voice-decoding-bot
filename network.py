from __future__ import annotations

import logging
import socket
import ssl
from typing import Any

import certifi
from aiogram.client.session.aiohttp import AiohttpSession

from log_security import mask_proxy_url

logger = logging.getLogger(__name__)


async def silent_notification_middleware(
    make_request: Any,
    bot: Any,
    method: Any,
) -> Any:
    """
    Гарантированно применяет bot.default.disable_notification ко всем исходящим методам Telegram API.

    В aiogram 3.x у SendMessage / SendDocument / Message.answer / Message.reply поле
    disable_notification по умолчанию равно None (а не Default("disable_notification")),
    из-за чего DefaultBotProperties(disable_notification=True) не подставляется автоматически.
    """
    if hasattr(method, "disable_notification") and getattr(method, "disable_notification", None) is None:
        default_props = getattr(bot, "default", None)
        default_silent = getattr(default_props, "disable_notification", None)
        if default_silent is not None:
            method = method.model_copy(update={"disable_notification": default_silent})
    return await make_request(bot, method)


def create_custom_session(
    proxy_url: str | None = None,
    timeout: float = 60.0,
    limit: int = 100,
) -> AiohttpSession:
    """
    Оптимизированная AiohttpSession для aiogram 3.x:
    - принудительный IPv4 (socket.AF_INET)
    - DNS-кэш 300 с и Keep-Alive 120 с
    - SOCKS5/HTTP прокси с локальным DNS-резолвом (rdns=False)
    - авто-подстановка disable_notification из DefaultBotProperties для всех send*-методов
    """
    session = AiohttpSession(proxy=proxy_url, limit=limit, timeout=timeout)
    session.middleware(silent_notification_middleware)

    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    session._connector_init.update(
        {
            "ssl": ssl_ctx,
            "family": socket.AF_INET,
            "ttl_dns_cache": 300,
            "keepalive_timeout": 120,
            "limit": limit,
        }
    )

    if proxy_url:
        # В aiogram 3 _retrieve_basic выставляет rdns=True; для локального WARP/SOCKS5 нужен False
        if "rdns" in session._connector_init:
            session._connector_init["rdns"] = False
        logger.info(
            "Telegram API: подключение через прокси %s (IPv4, rdns=False)",
            mask_proxy_url(proxy_url),
        )
    else:
        logger.info("Telegram API: прямое подключение (IPv4, DNS cache=300s, Keep-Alive=120s)")

    return session
