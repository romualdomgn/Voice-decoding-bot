from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
POLISH_PRIMARY_MODEL_ID = "gemini-3.5-flash"
VERSION_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?")

EXCLUDED_SUBSTRINGS = (
    "embedding",
    "imagen",
    "image",
    "nano-banana",
    "veo",
    "tts",
    "audio",
    "transcribe",
    "aqa",
    "bison",
    "gecko",
    "learnlm",
    "robotics",
    "computer-use",
    "deep-research",
    # Топовые / флагманские линейки (не для простых запросов расшифровки и саммари)
    "pro",
    "ultra",
    "argon",
    "carbon",
    "hydrogen",
    "neon",
)

FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-flash-lite-latest",
)


@dataclass(frozen=True)
class ModelInfo:
    model_id: str
    display_name: str


def is_allowed_flash_lite_model(model_id: str) -> bool:
    """Допускает только модели линейки Gemini Flash / Flash-Lite без топовых и медиа-моделей."""
    lower_id = model_id.strip().lower()
    if not lower_id.startswith("gemini-"):
        return False
    if "flash" not in lower_id:
        return False
    if any(bad in lower_id for bad in EXCLUDED_SUBSTRINGS):
        return False
    return True


def parse_version(model_id: str) -> tuple[int, int]:
    match = VERSION_RE.search(model_id.lower())
    if not match:
        return (0, 0)
    major = int(match.group(1))
    minor = int(match.group(2) or 0)
    return (major, minor)


def build_gemini_auto_lite_chain(models: list[ModelInfo]) -> list[str]:
    stable_lite: list[tuple[tuple[int, int], str]] = []
    preview_lite: list[tuple[tuple[int, int], str]] = []

    for m in models:
        mid = m.model_id.lower()
        if not is_allowed_flash_lite_model(mid):
            continue
        if "flash-lite" not in mid or mid.endswith("-latest"):
            continue
        ver = parse_version(mid)
        if "preview" in mid or "exp" in mid:
            preview_lite.append((ver, m.model_id))
        else:
            stable_lite.append((ver, m.model_id))

    stable_lite.sort(key=lambda item: item[0], reverse=True)
    preview_lite.sort(key=lambda item: item[0], reverse=True)

    chain = [mid for _, mid in stable_lite] + [mid for _, mid in preview_lite]
    if "gemini-flash-lite-latest" not in chain:
        chain.append("gemini-flash-lite-latest")
    return chain or ["gemini-3.5-flash-lite", "gemini-flash-lite-latest"]


def build_gemini_auto_chain(models: list[ModelInfo]) -> list[str]:
    stable_flash: list[tuple[tuple[int, int], str]] = []
    stable_lite: list[tuple[tuple[int, int], str]] = []

    for m in models:
        mid = m.model_id.lower()
        if not is_allowed_flash_lite_model(mid):
            continue
        if mid.endswith("-latest") or "preview" in mid or "exp" in mid:
            continue
        ver = parse_version(mid)
        if "flash-lite" in mid:
            stable_lite.append((ver, m.model_id))
        elif "flash" in mid:
            stable_flash.append((ver, m.model_id))

    stable_flash.sort(key=lambda item: item[0], reverse=True)
    stable_lite.sort(key=lambda item: item[0], reverse=True)

    chain = [mid for _, mid in stable_flash] + [mid for _, mid in stable_lite]
    for alias in ("gemini-flash-latest", "gemini-flash-lite-latest"):
        if alias not in chain:
            chain.append(alias)
    return chain or ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-flash-lite-latest"]


class RuntimeModelManager:
    def __init__(
        self,
        api_key: str,
        http_client: httpx.AsyncClient,
        cache_ttl_seconds: int = 21600,
        reserve_api_key: str | None = None,
    ) -> None:
        self._api_keys: list[tuple[str, str]] = [("primary", api_key)]
        if reserve_api_key and reserve_api_key != api_key:
            self._api_keys.append(("reserve", reserve_api_key))
        self._http = http_client
        self._cache_ttl = cache_ttl_seconds
        self._cached_models: list[ModelInfo] = []
        self._cache_ts: float = 0.0
        self._cooldowns: dict[str, float] = {}

    @property
    def key_slots(self) -> tuple[str, ...]:
        return tuple(key_id for key_id, _ in self._api_keys)

    @staticmethod
    def _cd_key(model_id: str, key_id: str | None = None) -> str:
        return f"{key_id}:{model_id}" if key_id else model_id

    def mark_cooldown(self, model_id: str, seconds: float, key_id: str | None = None) -> None:
        cd_key = self._cd_key(model_id, key_id)
        self._cooldowns[cd_key] = time.monotonic() + seconds
        logger.warning("Модель %s поставлена на cooldown на %d с", cd_key, int(seconds))

    def mark_key_cooldown(self, key_id: str, seconds: float) -> None:
        cd_key = f"{key_id}:*"
        self._cooldowns[cd_key] = time.monotonic() + seconds
        logger.warning("Ключ %s поставлен на cooldown на %d с", key_id, int(seconds))

    def clear_cooldown(self, model_id: str, key_id: str | None = None) -> None:
        self._cooldowns.pop(self._cd_key(model_id, key_id), None)
        if key_id:
            self._cooldowns.pop(f"{key_id}:*", None)

    def is_key_on_cooldown(self, key_id: str) -> bool:
        return time.monotonic() < self._cooldowns.get(f"{key_id}:*", 0.0)

    def is_on_cooldown(self, model_id: str, key_id: str | None = None) -> bool:
        now = time.monotonic()
        if key_id is not None:
            return (
                now < self._cooldowns.get(f"{key_id}:*", 0.0)
                or now < self._cooldowns.get(f"{key_id}:{model_id}", 0.0)
                or now < self._cooldowns.get(model_id, 0.0)
            )
        if now < self._cooldowns.get(model_id, 0.0):
            return True
        return all(self.is_on_cooldown(model_id, slot) for slot in self.key_slots)

    def active_cooldowns(self) -> dict[str, int]:
        now = time.monotonic()
        return {
            mid: int(until - now)
            for mid, until in self._cooldowns.items()
            if until > now
        }

    def prioritize_chain(self, chain: list[str]) -> list[str]:
        fresh = [m for m in chain if not self.is_on_cooldown(m)]
        cooled = [m for m in chain if self.is_on_cooldown(m)]
        return fresh + cooled if fresh else chain

    async def list_models(self, force_refresh: bool = False) -> tuple[list[ModelInfo], str | None]:
        now = time.monotonic()
        if not force_refresh and self._cached_models and (now - self._cache_ts) < self._cache_ttl:
            return self._cached_models, None

        fresh_keys = [pair for pair in self._api_keys if not self.is_key_on_cooldown(pair[0])]
        keys_to_try = fresh_keys if fresh_keys else self._api_keys
        last_exc: Exception | None = None

        for key_id, api_key in keys_to_try:
            try:
                resp = await self._http.get(
                    GEMINI_MODELS_URL,
                    headers={"x-goog-api-key": api_key},
                    params={"pageSize": 200},
                    timeout=httpx.Timeout(connect=10.0, read=20.0, write=10.0, pool=10.0),
                )
                if resp.status_code == 401:
                    self.mark_key_cooldown(key_id, 21600)
                resp.raise_for_status()
                payload = resp.json()
                raw_models = payload.get("models") or []

                filtered: list[ModelInfo] = []
                for item in raw_models:
                    methods = item.get("supportedGenerationMethods") or []
                    if "generateContent" not in methods:
                        continue
                    name = str(item.get("name") or "")
                    model_id = name.removeprefix("models/")
                    if not is_allowed_flash_lite_model(model_id):
                        continue
                    display_name = str(item.get("displayName") or model_id)
                    filtered.append(ModelInfo(model_id=model_id, display_name=display_name))

                filtered.sort(
                    key=lambda m: (
                        parse_version(m.model_id),
                        1 if "flash-lite" in m.model_id else 0,
                        0 if "preview" in m.model_id else 1,
                        m.model_id,
                    ),
                    reverse=True,
                )

                if filtered:
                    self._cached_models = filtered
                    self._cache_ts = now
                    return self._cached_models, None
                raise RuntimeError("API вернул пустой список моделей")
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Не удалось получить список моделей через ключ %s (%s)",
                    key_id,
                    type(exc).__name__,
                )

        warn = f"Не удалось обновить список моделей ({type(last_exc).__name__ if last_exc else 'Error'}); используется кэш/резерв."
        if self._cached_models:
            return self._cached_models, warn
        fallback = [ModelInfo(mid, mid) for mid in FALLBACK_MODELS]
        return fallback, warn

    async def resolve_flash_chain(self, selection: str) -> list[str]:
        sel = selection.strip()
        if sel == "auto_lite":
            models, _ = await self.list_models()
            return self.prioritize_chain(build_gemini_auto_lite_chain(models))
        if sel == "auto":
            models, _ = await self.list_models()
            return self.prioritize_chain(build_gemini_auto_chain(models))
        if "," in sel:
            explicit = [
                m.strip()
                for m in sel.split(",")
                if m.strip() and is_allowed_flash_lite_model(m.strip())
            ]
            if explicit:
                return self.prioritize_chain(explicit)
            logger.warning(
                "В списке моделей %r нет разрешённых Flash/Lite моделей — откат на auto_lite",
                sel,
            )
            models, _ = await self.list_models()
            return self.prioritize_chain(build_gemini_auto_lite_chain(models))
        if not is_allowed_flash_lite_model(sel):
            logger.warning(
                "Модель %r не относится к линейке Flash/Lite — автоматический откат на auto_lite",
                sel,
            )
            models, _ = await self.list_models()
            return self.prioritize_chain(build_gemini_auto_lite_chain(models))
        return [sel]

    async def resolve_polish_chain(self, selection: str) -> list[str]:
        """
        Цепочка моделей для текстовой вычитки после TinyASR:
        начинаем с gemini-3.5-flash, а при её недоступности переключаемся на Flash-Lite.
        """
        lite_chain = await self.resolve_flash_chain(selection)
        combined: list[str] = [POLISH_PRIMARY_MODEL_ID]
        for model_id in lite_chain:
            if model_id != POLISH_PRIMARY_MODEL_ID and model_id not in combined:
                combined.append(model_id)
        return self.prioritize_chain(combined)
