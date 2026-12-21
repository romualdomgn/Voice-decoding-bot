from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from urllib.parse import urlsplit, urlunsplit

_REGISTERED_SECRETS: set[str] = set()

_TELEGRAM_BOT_PATH_RE = re.compile(r"(/bot)(\d+):([^/?#\s'\"<>]+)")
_TELEGRAM_TOKEN_RE = re.compile(r"\b(\d{6,15}):([A-Za-z0-9_-]{25,})\b")
_GOOGLE_API_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")
_PROXY_CREDS_RE = re.compile(r"((?:https?|socks5h?|socks4a?)://)([^:@/\s'\"]+):([^@/\s'\"]+)@")
_QUERY_KEY_RE = re.compile(r"([?&](?:key|api_key|token)=)([^&\s'\"<>]+)", re.IGNORECASE)
_HEADER_SECRET_RE = re.compile(
    r"((?:x-goog-api-key|authorization)['\"]?\s*[:=]\s*['\"]?(?:Bearer\s+)?)([^'\"\s,}\]]+)",
    re.IGNORECASE,
)


def register_secrets(secrets: Iterable[str | None]) -> None:
    """Регистрирует точные значения секретов для гарантированного маскирования в логах и ошибках."""
    for item in secrets:
        if item:
            cleaned = item.strip()
            if len(cleaned) >= 4:
                _REGISTERED_SECRETS.add(cleaned)


def mask_proxy_url(proxy_url: str | None) -> str:
    """Скрывает логин и пароль в URL прокси перед записью в логи."""
    if not proxy_url:
        return ""
    try:
        parsed = urlsplit(proxy_url)
        if parsed.username is None and parsed.password is None:
            return proxy_url
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        masked_netloc = f"***:***@{host}{port}"
        return urlunsplit((parsed.scheme, masked_netloc, parsed.path, parsed.query, parsed.fragment))
    except Exception:
        return _PROXY_CREDS_RE.sub(r"\1***:***@", proxy_url)


def redact_secrets(text: str, extra_secrets: Iterable[str | None] = ()) -> str:
    """Удаляет токены, API-ключи и пароли прокси из произвольной строки."""
    if not text:
        return text

    result = text
    combined = set(_REGISTERED_SECRETS)
    for item in extra_secrets:
        if item:
            cleaned = item.strip()
            if len(cleaned) >= 4:
                combined.add(cleaned)

    # Сначала длинные значения, чтобы исключить частичное совпадение
    for secret in sorted(combined, key=len, reverse=True):
        if secret in result:
            result = result.replace(secret, "***REDACTED***")

    result = _TELEGRAM_BOT_PATH_RE.sub(r"\1\2:***", result)
    result = _TELEGRAM_TOKEN_RE.sub(r"\1:***", result)
    result = _GOOGLE_API_KEY_RE.sub("AIza***REDACTED***", result)
    result = _PROXY_CREDS_RE.sub(r"\1***:***@", result)
    result = _QUERY_KEY_RE.sub(r"\1***", result)
    result = _HEADER_SECRET_RE.sub(r"\1***", result)
    return result


class SecretRedactingFormatter(logging.Formatter):
    """Форматтер логов, маскирующий секреты и в сообщениях, и в traceback исключений."""

    def __init__(
        self,
        fmt: str | None = None,
        datefmt: str | None = None,
        secrets: Iterable[str | None] = (),
    ) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt)
        self._local_secrets: set[str] = set()
        self.add_secrets(secrets)

    def add_secrets(self, secrets: Iterable[str | None]) -> None:
        for item in secrets:
            if item:
                cleaned = item.strip()
                if len(cleaned) >= 4:
                    self._local_secrets.add(cleaned)

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        return redact_secrets(formatted, extra_secrets=self._local_secrets)


def install_log_redaction(
    secrets: Iterable[str | None] = (),
    fmt: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
) -> SecretRedactingFormatter:
    """Подключает SecretRedactingFormatter ко всем обработчикам корневого логгера."""
    register_secrets(secrets)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        root_logger.addHandler(logging.StreamHandler())

    installed: SecretRedactingFormatter | None = None
    for handler in root_logger.handlers:
        current = handler.formatter
        if isinstance(current, SecretRedactingFormatter):
            current.add_secrets(secrets)
            installed = current
        else:
            formatter = SecretRedactingFormatter(fmt=fmt, secrets=secrets)
            handler.setFormatter(formatter)
            installed = formatter

    assert installed is not None
    return installed
