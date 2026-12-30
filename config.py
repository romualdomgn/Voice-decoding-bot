from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PLACEHOLDER_SUBSTRINGS = (
    "***",
    "your_",
    "change_me",
    "example",
    "replace_me",
)

VALID_ENGINES = (
    "tinyasr_hybrid",
    "transcribe_smart",
    "transcribe_verbatim",
    "transcribe_diarize",
    "flash_lite",
    "flash_summary",
)


def _clean_secret(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if any(token in lowered for token in PLACEHOLDER_SUBSTRINGS):
        return None
    if set(cleaned) == {"*"}:
        return None
    return cleaned


def _parse_optional_int(raw: str | None, env_name: str) -> int | None:
    cleaned = _clean_secret(raw)
    if not cleaned:
        return None
    try:
        value = int(cleaned)
    except ValueError as exc:
        raise ValueError(f"Некорректное целое число в {env_name}: {cleaned!r}") from exc
    if value <= 0:
        raise ValueError(f"{env_name} должен быть положительным числом")
    return value


def _parse_id_set(raw: str | None) -> frozenset[int]:
    if not raw:
        return frozenset()
    result: set[int] = set()
    for part in raw.split(","):
        item = part.strip()
        if not item or "*" in item:
            continue
        try:
            result.add(int(item))
        except ValueError as exc:
            raise ValueError(f"Некорректный Telegram ID в .env: {item!r}") from exc
    return frozenset(result)


def _parse_bool(raw: str | None, default: bool = True) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on", "y")


def _parse_csv(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _extract_proxy_secrets(proxy_url: str | None) -> list[str]:
    if not proxy_url:
        return []
    found: list[str] = []
    try:
        parsed = urlsplit(proxy_url)
        if parsed.password:
            found.append(parsed.password)
    except Exception:
        pass
    return found


@dataclass(frozen=True)
class Config:
    bot_token: str = field(repr=False)
    gemini_api_key: str = field(repr=False)
    admin_ids: frozenset[int]
    user_ids: frozenset[int]
    allowed_ids: frozenset[int]
    default_engine: str
    gemini_models: str
    custom_vocabulary: tuple[str, ...]
    telegram_proxy: str | None = field(repr=False)
    gemini_proxy: str | None = field(repr=False)
    llm_timeout_seconds: float
    llm_auto_timeout_seconds: float
    model_cache_ttl_seconds: int
    db_path: Path
    gemini_api_key_reserve: str | None = field(default=None, repr=False)
    telegram_api_id: int | None = None
    telegram_api_hash: str | None = field(default=None, repr=False)
    max_mtproto_download_mb: int = 2000
    mtproto_download_workers: int = 4
    tinyasr_enabled: bool = True
    tinyasr_bin: Path = Path("/opt/tinyasr/tinyasr_cli")
    tinyasr_models_dir: Path = Path("/opt/tinyasr/models")
    tinyasr_beam: int = 0
    tinyasr_min_lang_prob: float = 0.55
    tinyasr_timeout_seconds: float = 300.0

    @property
    def has_mtproto(self) -> bool:
        return bool(self.telegram_api_id and self.telegram_api_hash)

    def secret_values(self) -> tuple[str, ...]:
        values: list[str] = [self.bot_token, self.gemini_api_key]
        if self.gemini_api_key_reserve:
            values.append(self.gemini_api_key_reserve)
        if self.telegram_api_hash:
            values.append(self.telegram_api_hash)
        values.extend(_extract_proxy_secrets(self.telegram_proxy))
        values.extend(_extract_proxy_secrets(self.gemini_proxy))
        return tuple(v for v in values if v)


def load_config(dotenv_path: str | Path | None = None) -> Config:
    if dotenv_path is not None:
        load_dotenv(dotenv_path=dotenv_path, override=False)
    else:
        load_dotenv(override=False)

    bot_token = _clean_secret(os.getenv("TELEGRAM_BOT_TOKEN"))
    if not bot_token:
        raise RuntimeError("Не задан валидный TELEGRAM_BOT_TOKEN в .env")

    gemini_api_key = _clean_secret(os.getenv("GEMINI_API_KEY"))
    if not gemini_api_key:
        raise RuntimeError("Не задан валидный GEMINI_API_KEY в .env")

    gemini_api_key_reserve = _clean_secret(os.getenv("GEMINI_API_KEY_RESERVE"))
    if gemini_api_key_reserve and gemini_api_key_reserve == gemini_api_key:
        logger.warning(
            "GEMINI_API_KEY_RESERVE совпадает с GEMINI_API_KEY — резервный ключ проигнорирован."
        )
        gemini_api_key_reserve = None

    telegram_api_id = _parse_optional_int(os.getenv("TELEGRAM_API_ID"), "TELEGRAM_API_ID")
    telegram_api_hash = _clean_secret(os.getenv("TELEGRAM_API_HASH"))
    if bool(telegram_api_id) != bool(telegram_api_hash):
        logger.warning(
            "Для MTProto-скачивания (>20 МБ) нужно указать оба поля: TELEGRAM_API_ID и TELEGRAM_API_HASH."
        )
        telegram_api_id = None
        telegram_api_hash = None

    max_mtproto_mb = min(
        2000,
        max(25, int(os.getenv("MAX_MTPROTO_DOWNLOAD_MB") or "2000")),
    )
    mtproto_workers = min(
        8,
        max(1, int(os.getenv("MTPROTO_DOWNLOAD_WORKERS") or "4")),
    )

    admin_ids = _parse_id_set(os.getenv("ADMIN_TELEGRAM_ID"))
    user_ids = _parse_id_set(os.getenv("USER_TELEGRAM_ID"))
    allowed_ids = admin_ids | user_ids
    if not allowed_ids:
        raise RuntimeError(
            "Задайте хотя бы один Telegram ID в ADMIN_TELEGRAM_ID или USER_TELEGRAM_ID"
        )

    default_engine = (os.getenv("DEFAULT_ENGINE") or "tinyasr_hybrid").strip()
    if default_engine not in VALID_ENGINES:
        default_engine = "tinyasr_hybrid"

    gemini_models = (os.getenv("GEMINI_MODELS") or "auto_lite").strip()
    custom_vocabulary = _parse_csv(os.getenv("CUSTOM_VOCABULARY"))

    telegram_proxy = (os.getenv("TELEGRAM_PROXY") or "").strip() or None
    gemini_proxy = (os.getenv("GEMINI_PROXY") or "").strip() or None

    llm_timeout = max(15.0, float(os.getenv("LLM_TIMEOUT_SECONDS") or "90"))
    llm_auto_timeout = min(
        120.0, max(10.0, float(os.getenv("LLM_AUTO_TIMEOUT_SECONDS") or "30"))
    )
    cache_ttl = max(300, int(os.getenv("MODEL_CACHE_TTL_SECONDS") or "21600"))
    db_path = Path(os.getenv("DB_PATH") or "data/voice_bot.db")
    tinyasr_enabled = _parse_bool(os.getenv("TINYASR_ENABLED"), default=True)
    tinyasr_bin = Path((os.getenv("TINYASR_BIN") or "/opt/tinyasr/tinyasr_cli").strip())
    tinyasr_models_dir = Path((os.getenv("TINYASR_MODELS_DIR") or "/opt/tinyasr/models").strip())
    tinyasr_beam = max(0, min(8, int(os.getenv("TINYASR_BEAM") or "0")))
    tinyasr_min_lang_prob = min(0.99, max(0.0, float(os.getenv("TINYASR_MIN_LANG_PROB") or "0.55")))
    tinyasr_timeout = max(30.0, float(os.getenv("TINYASR_TIMEOUT_SECONDS") or "300"))

    return Config(
        bot_token=bot_token,
        gemini_api_key=gemini_api_key,
        gemini_api_key_reserve=gemini_api_key_reserve,
        telegram_api_id=telegram_api_id,
        telegram_api_hash=telegram_api_hash,
        max_mtproto_download_mb=max_mtproto_mb,
        mtproto_download_workers=mtproto_workers,
        admin_ids=admin_ids,
        user_ids=user_ids,
        allowed_ids=allowed_ids,
        default_engine=default_engine,
        gemini_models=gemini_models,
        custom_vocabulary=custom_vocabulary,
        telegram_proxy=telegram_proxy,
        gemini_proxy=gemini_proxy,
        llm_timeout_seconds=llm_timeout,
        llm_auto_timeout_seconds=llm_auto_timeout,
        model_cache_ttl_seconds=cache_ttl,
        db_path=db_path,
        tinyasr_enabled=tinyasr_enabled,
        tinyasr_bin=tinyasr_bin,
        tinyasr_models_dir=tinyasr_models_dir,
        tinyasr_beam=tinyasr_beam,
        tinyasr_min_lang_prob=tinyasr_min_lang_prob,
        tinyasr_timeout_seconds=tinyasr_timeout,
    )
