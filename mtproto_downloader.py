from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import logging
from pathlib import Path
import tempfile
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from audio_utils import extract_audio_from_file_for_transcribe, mime_to_extension
from i18n import t
from log_security import mask_proxy_url, redact_secrets

if TYPE_CHECKING:
    from config import Config

logger = logging.getLogger(__name__)

StatusCallback = Callable[[str], Awaitable[None]]

MTPROTO_PART_SIZE_KB = 512
MTPROTO_PART_SIZE_BYTES = MTPROTO_PART_SIZE_KB * 1024  # 524 288 байт — максимум Telegram MTProto


def is_cryptg_active() -> bool:
    """Возвращает True, если в Telethon активно C-ускорение шифрования cryptg."""
    try:
        import telethon.crypto.aes as tl_aes

        return getattr(tl_aes, "cryptg", None) is not None
    except Exception:
        return False


def parse_telethon_proxy(proxy_url: str | None) -> dict[str, Any] | None:
    """
    Преобразует URL прокси (например, socks5://127.0.0.1:49000 или http://user:pass@host:8080)
    в словарь формата Telethon (требует python-socks[asyncio]).
    Выставляет rdns=False для совместимости с локальным Cloudflare WARP SOCKS5.
    """
    if not proxy_url or not proxy_url.strip():
        return None
    parsed = urlsplit(proxy_url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme in ("socks5", "socks5h"):
        proxy_type = "socks5"
    elif scheme in ("socks4", "socks4a"):
        proxy_type = "socks4"
    elif scheme in ("http", "https"):
        proxy_type = "http"
    else:
        raise ValueError(f"Неподдерживаемый протокол прокси для Telethon: {scheme!r}")

    if not parsed.hostname or not parsed.port:
        raise ValueError(f"В адресе прокси не указан хост или порт: {mask_proxy_url(proxy_url)}")

    proxy_dict: dict[str, Any] = {
        "proxy_type": proxy_type,
        "addr": parsed.hostname,
        "port": int(parsed.port),
        "rdns": False,
    }
    if parsed.username:
        proxy_dict["username"] = parsed.username
    if parsed.password:
        proxy_dict["password"] = parsed.password
    return proxy_dict


def _extract_media_size(media: Any) -> int:
    if media is None:
        return 0
    for obj in (media, getattr(media, "document", None)):
        size = getattr(obj, "size", 0)
        if isinstance(size, int) and size > 0:
            return size
    return 0


class MtprotoMediaDownloader:
    """
    Ленивый MTProto-клиент (Telethon) для быстрого скачивания больших видео и аудиофайлов (>20 МБ, до 2 ГБ)
    в несколько параллельных 512 КБ потоков с последующим извлечением лёгкой аудиодорожки через ffmpeg.
    Авторизуется строго по TELEGRAM_BOT_TOKEN (без доступа к личному аккаунту).
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._session_path = config.db_path.parent / "telethon_bot"
        self._client: Any | None = None
        self._lock = asyncio.Lock()

    @property
    def is_enabled(self) -> bool:
        return self._config.has_mtproto

    @property
    def max_download_bytes(self) -> int:
        return self._config.max_mtproto_download_mb * 1024 * 1024

    @property
    def workers_count(self) -> int:
        return min(8, max(1, int(getattr(self._config, "mtproto_download_workers", 4))))

    async def _ensure_client(self) -> Any:
        if not self.is_enabled:
            raise RuntimeError(
                "MTProto-скачивание не настроено: укажите TELEGRAM_API_ID и TELEGRAM_API_HASH в .env."
            )

        async with self._lock:
            if self._client is not None and self._client.is_connected():
                return self._client

            try:
                from telethon import TelegramClient
            except ImportError as exc:
                raise RuntimeError(
                    "Не установлена библиотека telethon (выполните: ./venv/bin/pip install -r requirements.txt)."
                ) from exc

            self._session_path.parent.mkdir(parents=True, exist_ok=True)
            proxy_dict = parse_telethon_proxy(self._config.telegram_proxy)

            if self._client is None:
                self._client = TelegramClient(
                    str(self._session_path),
                    int(self._config.telegram_api_id or 0),
                    str(self._config.telegram_api_hash or ""),
                    proxy=proxy_dict,
                    use_ipv6=False,
                    receive_updates=False,
                    request_retries=3,
                    connection_retries=3,
                )

            await self._client.start(bot_token=self._config.bot_token)
            cryptg_on = is_cryptg_active()
            if proxy_dict:
                logger.info(
                    "Telethon MTProto-клиент подключён через прокси %s (IPv4, workers=%d, cryptg=%s)",
                    mask_proxy_url(self._config.telegram_proxy),
                    self.workers_count,
                    cryptg_on,
                )
            else:
                logger.info(
                    "Telethon MTProto-клиент подключён напрямую (IPv4, workers=%d, cryptg=%s)",
                    self.workers_count,
                    cryptg_on,
                )
            if not cryptg_on:
                logger.warning(
                    "Библиотека cryptg не установлена — скачивание MTProto идёт через медленный pyaes. "
                    "Установите: ./venv/bin/pip install cryptg"
                )
            return self._client

    async def close(self) -> None:
        async with self._lock:
            if self._client is not None:
                try:
                    await self._client.disconnect()
                except Exception as exc:
                    logger.debug("Telethon disconnect error: %s", redact_secrets(str(exc)))
                self._client = None

    async def _download_parallel_from_location(
        self,
        client: Any,
        input_location: Any,
        dc_id: int | None,
        dest_path: Path,
        file_size: int,
        progress_callback: Callable[[int, int], None] | None,
    ) -> int:
        """
        Параллельно скачивает чанки по 512 КБ (interleaved stride) через _DirectDownloadIter
        напрямую в целевой файл на диске без буферизации всего видео в оперативной памяти.
        """
        total_chunks = (file_size + MTPROTO_PART_SIZE_BYTES - 1) // MTPROTO_PART_SIZE_BYTES
        workers = min(self.workers_count, max(1, total_chunks))
        stride = workers * MTPROTO_PART_SIZE_BYTES
        downloaded_bytes = 0

        with open(dest_path, "wb") as fd:
            async def _worker(worker_idx: int) -> None:
                nonlocal downloaded_bytes
                offset = worker_idx * MTPROTO_PART_SIZE_BYTES
                if offset >= file_size:
                    return

                stream = client.iter_download(
                    input_location,
                    offset=offset,
                    stride=stride,
                    limit=None,
                    chunk_size=MTPROTO_PART_SIZE_BYTES,
                    request_size=MTPROTO_PART_SIZE_BYTES,
                    file_size=None,
                    dc_id=dc_id,
                )
                pos = offset
                try:
                    async for chunk in stream:
                        if not chunk or pos >= file_size:
                            break
                        remaining = file_size - pos
                        if len(chunk) > remaining:
                            chunk = chunk[:remaining]
                        fd.seek(pos)
                        fd.write(chunk)
                        downloaded_bytes += len(chunk)
                        if progress_callback:
                            progress_callback(min(downloaded_bytes, file_size), file_size)
                        pos += stride
                        if pos >= file_size:
                            break
                finally:
                    close_fn = getattr(stream, "close", None)
                    if callable(close_fn):
                        res = close_fn()
                        if asyncio.iscoroutine(res):
                            await res

            await asyncio.gather(*(_worker(i) for i in range(workers)))

        if downloaded_bytes < file_size or not dest_path.exists() or dest_path.stat().st_size < file_size:
            raise RuntimeError(
                f"Неполная параллельная загрузка ({downloaded_bytes} из {file_size} байт)"
            )
        return workers

    async def _download_media_object(
        self,
        client: Any,
        media: Any,
        dest_path: Path,
        known_file_size: int,
        progress_callback: Callable[[int, int], None] | None,
    ) -> tuple[Path, int]:
        """
        Скачивает объект media: сначала пробует параллельную загрузку 512 КБ-чанками,
        при любом сбое откатывается на последовательный download_file с part_size_kb=512.
        Возвращает (path, used_workers).
        """
        from telethon import utils as tl_utils

        effective_size = known_file_size if known_file_size > 0 else _extract_media_size(media)
        dc_id, input_location = tl_utils.get_input_location(media)

        if effective_size > MTPROTO_PART_SIZE_BYTES and self.workers_count > 1:
            try:
                used_workers = await self._download_parallel_from_location(
                    client=client,
                    input_location=input_location,
                    dc_id=dc_id,
                    dest_path=dest_path,
                    file_size=effective_size,
                    progress_callback=progress_callback,
                )
                return dest_path, used_workers
            except Exception as exc:
                logger.warning(
                    "Параллельная загрузка MTProto (%d потоков) не удалась (%s) — переключаюсь на 512 КБ в 1 поток",
                    self.workers_count,
                    type(exc).__name__,
                )
                if dest_path.exists():
                    dest_path.unlink(missing_ok=True)

        await client.download_file(
            input_location,
            file=str(dest_path),
            part_size_kb=MTPROTO_PART_SIZE_KB,
            file_size=effective_size or None,
            dc_id=dc_id,
            progress_callback=progress_callback,
        )
        if not dest_path.exists() or dest_path.stat().st_size == 0:
            raise RuntimeError("Скачанный через download_file файл оказался пустым.")
        return dest_path, 1

    async def _download_to_path(
        self,
        client: Any,
        file_id: str,
        dest_path: Path,
        file_size: int,
        chat_id: int | None,
        message_id: int | None,
        progress_callback: Callable[[int, int], None] | None,
    ) -> tuple[Path, int]:
        from telethon import utils as tl_utils

        media: Any = None
        if file_id:
            try:
                media = tl_utils.resolve_bot_file_id(file_id)
            except Exception as exc:
                logger.debug("resolve_bot_file_id failed: %s", redact_secrets(str(exc)))
                media = None

        if media is not None:
            try:
                return await self._download_media_object(
                    client=client,
                    media=media,
                    dest_path=dest_path,
                    known_file_size=file_size,
                    progress_callback=progress_callback,
                )
            except Exception as exc:
                if chat_id is None or message_id is None:
                    raise
                logger.warning(
                    "Скачивание по file_id через Telethon не удалось (%s) — пробую получить сообщение напрямую",
                    type(exc).__name__,
                )
                if dest_path.exists():
                    dest_path.unlink(missing_ok=True)

        if chat_id is not None and message_id is not None:
            msg = await client.get_messages(chat_id, ids=message_id)
            if msg and getattr(msg, "media", None):
                return await self._download_media_object(
                    client=client,
                    media=msg.media,
                    dest_path=dest_path,
                    known_file_size=file_size,
                    progress_callback=progress_callback,
                )

        raise RuntimeError("Не удалось скачать медиафайл через Telethon MTProto.")

    async def download_and_extract_audio(
        self,
        file_id: str,
        mime_type: str,
        file_size: int = 0,
        chat_id: int | None = None,
        message_id: int | None = None,
        on_status: StatusCallback | None = None,
        ui_lang: str = "ru",
    ) -> tuple[bytes, str]:
        """
        Скачивает большой файл во временную директорию на диске через Telethon MTProto,
        сразу извлекает лёгкую аудиодорожку через ffmpeg и удаляет исходный тяжёлый файл.
        """
        if file_size > self.max_download_bytes:
            raise RuntimeError(
                t(ui_lang, "media_too_large_mtproto", max_mb=self._config.max_mtproto_download_mb)
            )

        if on_status:
            size_mb = max(1, round(file_size / (1024 * 1024))) if file_size > 0 else 0
            if size_mb > 0:
                await on_status(t(ui_lang, "mtproto_downloading_mb", size_mb=size_mb))
            else:
                await on_status(t(ui_lang, "mtproto_downloading"))

        client = await self._ensure_client()
        loop = asyncio.get_running_loop()
        last_emit_ts = 0.0
        last_pct = -1
        pending_tasks: set[asyncio.Task[Any]] = set()

        def _progress(received: int, total: int) -> None:
            nonlocal last_emit_ts, last_pct
            if not on_status:
                return
            effective_total = total if total > 0 else file_size
            now = time.monotonic()
            if effective_total > 0:
                pct = min(100, int(received * 100 / effective_total))
                if (now - last_emit_ts) < 2.5 and (pct - last_pct) < 20 and pct < 100:
                    return
                last_emit_ts = now
                last_pct = pct
                rec_mb = received / (1024 * 1024)
                tot_mb = effective_total / (1024 * 1024)
                msg = t(
                    ui_lang,
                    "mtproto_progress",
                    pct=pct,
                    rec_mb=f"{rec_mb:.1f}",
                    tot_mb=f"{tot_mb:.1f}",
                )
            else:
                if (now - last_emit_ts) < 2.5:
                    return
                last_emit_ts = now
                rec_mb = received / (1024 * 1024)
                msg = t(ui_lang, "mtproto_progress_unknown", rec_mb=f"{rec_mb:.1f}")

            task = loop.create_task(on_status(msg))
            pending_tasks.add(task)
            task.add_done_callback(pending_tasks.discard)

        ext = mime_to_extension(mime_type)
        started_at = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="voice_bot_mtproto_") as tmpdir:
            dest_path = Path(tmpdir) / f"media{ext}"
            downloaded_path, used_workers = await self._download_to_path(
                client=client,
                file_id=file_id,
                dest_path=dest_path,
                file_size=file_size,
                chat_id=chat_id,
                message_id=message_id,
                progress_callback=_progress if on_status else None,
            )

            if pending_tasks:
                await asyncio.gather(*list(pending_tasks), return_exceptions=True)

            elapsed = max(0.01, time.monotonic() - started_at)
            actual_bytes = downloaded_path.stat().st_size
            actual_mb = actual_bytes / (1024 * 1024)
            speed_mbs = actual_mb / elapsed
            logger.info(
                "MTProto: скачан файл %.1f МБ за %.1f с (%.2f МБ/с, workers=%d, part=%d КБ, cryptg=%s, mime=%s)",
                actual_mb,
                elapsed,
                speed_mbs,
                used_workers,
                MTPROTO_PART_SIZE_KB,
                is_cryptg_active(),
                mime_type,
            )
            if on_status:
                await on_status(t(ui_lang, "mtproto_extracting"))

            return await extract_audio_from_file_for_transcribe(downloaded_path)
