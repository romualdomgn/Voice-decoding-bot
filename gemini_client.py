from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from audio_utils import convert_media_for_transcribe
from youtube_utils import split_text_for_proofreading
from config import Config
from i18n import normalize_translate_lang, strip_speaker_labels, t, translate_lang_info
from log_security import redact_secrets
from model_registry import RuntimeModelManager, parse_version

logger = logging.getLogger(__name__)

StatusCallback = Callable[[str], Awaitable[None]]
VocabProvider = Callable[[], list[str]]

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
TRANSCRIBE_MODEL_ID = "gemini-3.5-transcribe"

_DIRECT_TRANSCRIBE_MIMES = frozenset({"audio/wav", "audio/mp3", "audio/ogg"})
_MIME_ALIASES = {
    "audio/mpeg": "audio/mp3",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
}

PROMPT_TRANSCRIBE = (
    "Сделай точную текстовую расшифровку этого аудио на языке оригинала. "
    "Расставь знаки препинания и разбей на абзацы для удобства чтения. "
    "Не добавляй вступлений и комментариев от себя — верни только текст."
)

PROMPT_TRANSCRIBE_SMART = (
    "Сделай аккуратную текстовую расшифровку этого аудио на языке оригинала: "
    "убери слова-паразиты, заминки и оговорки, сохранив точный смысл, цифры и термины. "
    "Расставь знаки препинания и разбей на абзацы. "
    "Не добавляй вступлений и комментариев от себя — верни только текст."
)

PROMPT_TRANSCRIBE_VERBATIM = (
    "Сделай максимально дословную расшифровку этого аудио на языке оригинала без перефразирования. "
    "Расставь знаки препинания. "
    "Не добавляй вступлений и комментариев от себя — верни только текст."
)

PROMPT_TRANSCRIBE_DIARIZE = (
    "Сделай точную расшифровку этого аудио на языке оригинала с разделением по репликам спикеров "
    "в формате «Спикер 1:», «Спикер 2:» (если слышен один человек, просто верни чистый текст с пунктуацией). "
    "Не добавляй вступлений и комментариев от себя."
)

PROMPT_TRANSCRIBE_DIARIZE_EN = (
    "Transcribe this audio accurately in its original language, separating speakers "
    "as 'Speaker 1:', 'Speaker 2:' (if there is only one speaker, return plain punctuated text). "
    "Do not add any introductions or comments."
)

PROMPT_DETECT_LANGUAGE = (
    "Detect the primary language of the following text and reply ONLY with its ISO 639-1 "
    "two-letter lowercase code (for example: ru, en, de, it, es, pt, hi, zh, ja, uk, fr). "
    "If you cannot determine the language, reply with: unknown."
)

PROMPT_TRANSCRIBE_AND_SUMMARY = (
    "Сделай обработку этого аудио на языке оригинала и верни строго два блока:\n"
    "1) Краткое резюме — 2–5 коротких пунктов с главными мыслями и договорённостями.\n"
    "2) Полная расшифровка — точный текст с пунктуацией и абзацами.\n"
    "Не добавляй лишних комментариев от себя."
)

PROMPT_SUMMARY_TEXT = (
    "Сделай краткое и структурированное резюме (TL;DR) этой расшифровки голосового сообщения "
    "на языке оригинала: 3–6 конкретных буллитов с главными тезисами, цифрами и задачами. "
    "Без воды и вступлений."
)

PROMPT_POLISH_TRANSCRIPT = (
    "You are an accurate speech-to-text proofreader. "
    "Proofread the transcript below in its ORIGINAL language (NEVER translate it into another language). "
    "Fix speech recognition errors, homophones, misheard words using surrounding context, "
    "capitalization of proper nouns and brands, and minor punctuation flaws. "
    "Preserve the exact meaning, facts, numbers, tone, and paragraph breaks without rewriting or summarizing. "
    "Return ONLY the corrected transcript with no introductions or comments."
)

PROMPT_PROOFREAD_SUBTITLES = (
    "Вычитай и приведи в читаемый вид эти сырые субтитры YouTube на языке оригинала (НЕ переводи). "
    "Расставь знаки препинания, заглавные буквы и разбей текст на логические абзацы. "
    "Исправь очевидные ошибки автоматического распознавания и омофоны, убери технические метки вроде [музыка]/[Music], "
    "при этом полностью сохрани смысл, все факты, имена, цифры и термины. "
    "Не сокращай текст и не добавляй вступлений или комментариев от себя — верни только вычитанный текст."
)

PROMPT_TRANSCRIBE_YOUTUBE_DIRECT = (
    "Сделай аккуратную текстовую расшифровку речи из этого видео YouTube на языке оригинала: "
    "убери слова-паразиты, заминки и оговорки, сохранив точный смысл, цифры и термины. "
    "Расставь знаки препинания и разбей на абзацы. "
    "Не добавляй вступлений и комментариев от себя — верни только текст."
)

PROMPT_TRANSCRIBE_YOUTUBE_DIRECT_SUMMARY = (
    "Обработай речь из этого видео YouTube на языке оригинала и верни строго два блока:\n"
    "1) Краткое резюме — 3–6 конкретных пунктов с главными мыслями и выводами.\n"
    "2) Полная расшифровка — аккуратный текст речи с пунктуацией и абзацами.\n"
    "Не добавляй лишних комментариев от себя."
)

_RESPONSE_CONTAINERS = (
    "outputs",
    "output",
    "steps",
    "candidates",
    "result",
    "response",
    "messages",
    "turns",
)
_IGNORED_KEYS = {"input", "inputs", "request", "usage", "usage_metadata", "metadata"}
_PUNCT_NO_LEADING_SPACE = frozenset({",", ".", "!", "?", ";", ":", ")", "]", "»", "%"})


def format_exc_brief(exc: BaseException) -> str:
    msg = redact_secrets(str(exc).strip())
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def normalize_transcribe_mime(mime_type: str) -> str:
    base = (mime_type or "").lower().split(";")[0].strip()
    return _MIME_ALIASES.get(base, base or "application/octet-stream")


def _summarize_payload_for_log(data: Any, max_chars: int = 800) -> str:
    def _strip_large(obj: Any) -> Any:
        if isinstance(obj, dict):
            cleaned: dict[str, Any] = {}
            for k, v in obj.items():
                if k in ("data", "inlineData") and isinstance(v, (str, dict)):
                    cleaned[k] = "<omitted>"
                else:
                    cleaned[k] = _strip_large(v)
            return cleaned
        if isinstance(obj, list):
            return [_strip_large(item) for item in obj[:10]]
        if isinstance(obj, str) and len(obj) > 200:
            return obj[:200] + "..."
        return obj

    try:
        raw = json.dumps(_strip_large(data), ensure_ascii=False)
    except Exception:
        raw = repr(data)
    return raw[:max_chars]


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    model_label: str
    fallback_used: bool = False
    key_used: str = "primary"


class GeminiHybridClient:
    def __init__(
        self,
        config: Config,
        vocab_provider: VocabProvider | None = None,
    ) -> None:
        self.config = config
        self._vocab_provider: VocabProvider = (
            vocab_provider if vocab_provider is not None else lambda: list(config.custom_vocabulary)
        )
        self._api_keys: list[tuple[str, str]] = [("primary", config.gemini_api_key)]
        if config.gemini_api_key_reserve and config.gemini_api_key_reserve != config.gemini_api_key:
            self._api_keys.append(("reserve", config.gemini_api_key_reserve))

        self.http = httpx.AsyncClient(
            proxy=config.gemini_proxy,
            limits=httpx.Limits(
                max_connections=20,
                max_keepalive_connections=10,
                keepalive_expiry=120.0,
            ),
        )
        self.registry = RuntimeModelManager(
            api_key=config.gemini_api_key,
            reserve_api_key=config.gemini_api_key_reserve,
            http_client=self.http,
            cache_ttl_seconds=config.model_cache_ttl_seconds,
        )

    @property
    def has_reserve_key(self) -> bool:
        return len(self._api_keys) > 1

    def get_vocabulary(self) -> list[str]:
        return [term.strip() for term in self._vocab_provider() if term and term.strip()][:1000]

    async def close(self) -> None:
        await self.http.aclose()

    async def _post_with_wait_status(
        self,
        url: str,
        payload: dict[str, Any],
        read_timeout: float,
        on_status: StatusCallback | None,
        api_key: str | None = None,
        ui_lang: str = "ru",
    ) -> httpx.Response:
        done = asyncio.Event()
        key_to_use = api_key or self.config.gemini_api_key

        async def _watcher() -> None:
            if not on_status:
                return
            marks = (
                (1.5, t(ui_lang, "gemini_wait_1")),
                (15.0, t(ui_lang, "gemini_wait_15")),
                (35.0, t(ui_lang, "gemini_wait_35")),
            )
            elapsed = 0.0
            for target, msg in marks:
                wait_for = target - elapsed
                try:
                    await asyncio.wait_for(done.wait(), timeout=wait_for)
                    return
                except asyncio.TimeoutError:
                    elapsed = target
                    await on_status(msg)

        watcher_task = asyncio.create_task(_watcher())
        try:
            timeout = httpx.Timeout(connect=10.0, read=read_timeout, write=30.0, pool=10.0)
            return await self.http.post(
                url,
                json=payload,
                headers={"x-goog-api-key": key_to_use},
                timeout=timeout,
            )
        finally:
            done.set()
            watcher_task.cancel()
            try:
                await watcher_task
            except asyncio.CancelledError:
                pass

    @staticmethod
    def _extract_generate_content_text(data: dict[str, Any]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = (candidates[0].get("content") or {}).get("parts") or []
        visible = [
            str(part.get("text") or "")
            for part in parts
            if isinstance(part, dict) and not part.get("thought") and part.get("text")
        ]
        return "".join(visible).strip()

    @staticmethod
    def _extract_interaction_text(
        data: dict[str, Any],
        with_diarization: bool,
        speaker_prefix: str = "Спикер",
    ) -> str:
        if not isinstance(data, dict):
            return ""

        error = data.get("error")
        if error:
            if isinstance(error, dict):
                msg = error.get("message") or json.dumps(error, ensure_ascii=False)
            else:
                msg = str(error)
            raise RuntimeError(f"Interactions API вернул ошибку: {msg}")

        if str(data.get("status") or "").lower() == "failed":
            raise RuntimeError(
                f"Interactions API завершился со статусом failed: {_summarize_payload_for_log(data, 400)}"
            )

        if with_diarization:
            diarized = _format_diarized_interaction(data, speaker_prefix=speaker_prefix)
            if diarized:
                return diarized

        if isinstance(data.get("output_text"), str) and data["output_text"].strip():
            return data["output_text"].strip()

        chunks: list[str] = []
        _collect_interaction_texts(data, chunks)
        return "\n".join(chunks).strip()

    async def _call_flash_chain(
        self,
        flash_selection: str,
        parts: list[dict[str, Any]],
        on_status: StatusCallback | None,
        fallback_used: bool = False,
        ui_lang: str = "ru",
        max_output_tokens: int = 8192,
        chain_override: list[str] | None = None,
        read_timeout_override: float | None = None,
    ) -> TranscriptionResult:
        chain = (
            list(chain_override)
            if chain_override
            else await self.registry.resolve_flash_chain(flash_selection)
        )
        # Для каждой модели сначала пробуем основной ключ, затем резервный (если задан).
        all_candidates = [
            (key_id, api_key, model_id)
            for model_id in chain
            for key_id, api_key in self._api_keys
        ]
        fresh = [
            cand for cand in all_candidates if not self.registry.is_on_cooldown(cand[2], cand[0])
        ]
        cooled = [
            cand for cand in all_candidates if self.registry.is_on_cooldown(cand[2], cand[0])
        ]
        ordered = fresh + cooled if fresh else all_candidates

        has_alternatives = len(ordered) > 1
        read_timeout = (
            self.config.llm_auto_timeout_seconds
            if has_alternatives
            else self.config.llm_timeout_seconds
        )
        if read_timeout_override is not None:
            read_timeout = max(read_timeout, read_timeout_override)
        max_attempts_per_candidate = 1 if has_alternatives else 2
        last_error = "Неизвестная ошибка Gemini API"

        for key_id, api_key, model_id in ordered:
            url = f"{GEMINI_BASE_URL}/models/{model_id}:generateContent"
            gen_cfg: dict[str, Any] = {"maxOutputTokens": max_output_tokens}
            major, _ = parse_version(model_id)
            if major >= 3:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}

            payload = {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": gen_cfg,
            }

            for attempt in range(max_attempts_per_candidate):
                if on_status:
                    key_hint = t(ui_lang, "gemini_key_hint_reserve") if key_id == "reserve" else ""
                    suffix = t(ui_lang, "gemini_retry_suffix", attempt=attempt + 1) if attempt > 0 else ""
                    await on_status(
                        t(ui_lang, "gemini_flash_req", model=model_id, key_hint=key_hint, suffix=suffix)
                    )
                try:
                    resp = await self._post_with_wait_status(
                        url, payload, read_timeout, on_status, api_key=api_key, ui_lang=ui_lang
                    )
                    if resp.status_code == 200:
                        text = self._extract_generate_content_text(resp.json())
                        if not text:
                            last_error = f"{key_id}:{model_id} вернула пустой ответ"
                            break
                        self.registry.clear_cooldown(model_id, key_id)
                        mode_tag = (
                            f" ({flash_selection})"
                            if flash_selection in ("auto_lite", "auto")
                            else ""
                        )
                        return TranscriptionResult(
                            text=text,
                            model_label=f"{model_id}{mode_tag}",
                            fallback_used=fallback_used,
                            key_used=key_id,
                        )

                    status = resp.status_code
                    body_brief = redact_secrets(resp.text[:250].strip())
                    last_error = f"{key_id}:{model_id}: HTTP {status} {body_brief}"

                    if status == 401:
                        self.registry.mark_key_cooldown(key_id, 21600)
                        break
                    if status in (403, 404):
                        self.registry.mark_cooldown(model_id, 21600, key_id=key_id)
                        break
                    if status in (429, 500, 502, 503, 504):
                        self.registry.mark_cooldown(model_id, 600, key_id=key_id)
                        if not has_alternatives and attempt + 1 < max_attempts_per_candidate:
                            await asyncio.sleep(2.0)
                            continue
                        break
                    raise RuntimeError(last_error)
                except httpx.TimeoutException as exc:
                    last_error = f"{key_id}:{model_id}: {format_exc_brief(exc)}"
                    self.registry.mark_cooldown(model_id, 600, key_id=key_id)
                    if not has_alternatives and attempt + 1 < max_attempts_per_candidate:
                        await asyncio.sleep(2.0)
                        continue
                    break
                except httpx.HTTPError as exc:
                    last_error = f"{key_id}:{model_id}: {format_exc_brief(exc)}"
                    if not has_alternatives and attempt + 1 < max_attempts_per_candidate:
                        await asyncio.sleep(2.0)
                        continue
                    break

        raise RuntimeError(
            f"Не удалось получить ответ от Gemini Flash-Lite. Последняя ошибка: {last_error}"
        )

    async def transcribe_flash_lite(
        self,
        media_bytes: bytes,
        mime_type: str,
        flash_selection: str,
        with_summary: bool = False,
        on_status: StatusCallback | None = None,
        custom_prompt: str | None = None,
        fallback_used: bool = False,
        ui_lang: str = "ru",
    ) -> TranscriptionResult:
        if not media_bytes:
            raise RuntimeError("Скачанный из Telegram файл оказался пустым (0 байт).")
        b64 = base64.b64encode(media_bytes).decode("ascii")
        if custom_prompt is not None:
            prompt = custom_prompt
        else:
            prompt = PROMPT_TRANSCRIBE_AND_SUMMARY if with_summary else PROMPT_TRANSCRIBE
            vocab = self.get_vocabulary()
            if vocab:
                prompt = f"{prompt}\nУчитывай правильное написание терминов: {', '.join(vocab[:100])}."
        parts = [
            {"inlineData": {"mimeType": mime_type, "data": b64}},
            {"text": prompt},
        ]
        return await self._call_flash_chain(
            flash_selection,
            parts,
            on_status,
            fallback_used=fallback_used,
            ui_lang=ui_lang,
        )

    async def _fallback_to_flash(
        self,
        media_bytes: bytes,
        mime_type: str,
        flash_selection: str,
        mode: str,
        on_status: StatusCallback | None,
        ui_lang: str = "ru",
    ) -> TranscriptionResult:
        if mode == "diarize":
            prompt = PROMPT_TRANSCRIBE_DIARIZE_EN if ui_lang == "en" else PROMPT_TRANSCRIBE_DIARIZE
        elif mode == "verbatim":
            prompt = PROMPT_TRANSCRIBE_VERBATIM
        else:
            prompt = PROMPT_TRANSCRIBE_SMART

        vocab = self.get_vocabulary()
        if vocab and mode != "diarize":
            vocab_str = ", ".join(vocab[:100])
            prompt = f"{prompt}\nУчитывай правильное написание терминов: {vocab_str}."

        return await self.transcribe_flash_lite(
            media_bytes=media_bytes,
            mime_type=mime_type,
            flash_selection=flash_selection,
            on_status=on_status,
            custom_prompt=prompt,
            fallback_used=True,
            ui_lang=ui_lang,
        )

    def _build_interaction_payload(
        self,
        audio_bytes: bytes,
        audio_mime: str,
        mode: str,
    ) -> tuple[dict[str, Any], bool]:
        b64 = base64.b64encode(audio_bytes).decode("ascii")

        # Строгий snake_case для REST /v1beta/interactions;
        # custom_vocabulary несовместим с diarization_mode="speaker" (HTTP 400).
        tx_cfg: dict[str, Any] = {}
        with_diarization = False
        vocab = self.get_vocabulary()

        if mode == "diarize":
            with_diarization = True
            tx_cfg["mode"] = {
                "type": "verbatim",
                "diarization_mode": "speaker",
            }
        elif mode == "verbatim":
            tx_cfg["mode"] = {"type": "verbatim"}
            if vocab:
                tx_cfg["custom_vocabulary"] = vocab
        else:
            tx_cfg["mode"] = {"type": "smart"}
            if vocab:
                tx_cfg["custom_vocabulary"] = vocab

        payload: dict[str, Any] = {
            "model": TRANSCRIBE_MODEL_ID,
            "store": False,
            "stream": False,
            "input": [
                {
                    "type": "audio",
                    "data": b64,
                    "mime_type": audio_mime,
                }
            ],
            "generation_config": {
                "transcription_config": tx_cfg,
            },
        }
        return payload, with_diarization

    async def _run_transcribe_dedicated_keys(
        self,
        media_bytes: bytes,
        mime_type: str,
        is_video_note: bool,
        mode: str,
        on_status: StatusCallback | None,
        keys_to_try: list[tuple[str, str]],
        has_flash_fallback: bool,
        ui_lang: str = "ru",
    ) -> TranscriptionResult:
        audio_bytes = media_bytes
        audio_mime = normalize_transcribe_mime(mime_type)
        transcoded = False

        logger.info(
            "Transcribe 3.5 (%s): исходный файл %d байт, mime=%s (norm=%s), is_video_note=%s",
            mode,
            len(media_bytes),
            mime_type,
            audio_mime,
            is_video_note,
        )

        # Видео и нестандартные аудиоформаты сразу перекодируем через временный файл в чистый 16 кГц WAV
        if is_video_note or audio_mime.startswith("video/") or audio_mime not in _DIRECT_TRANSCRIBE_MIMES:
            if on_status:
                await on_status(t(ui_lang, "gemini_ffmpeg"))
            audio_bytes, audio_mime = await convert_media_for_transcribe(media_bytes, mime_type=mime_type)
            transcoded = True
            logger.info(
                "Transcribe 3.5 (%s): после ffmpeg %d байт, mime=%s",
                mode,
                len(audio_bytes),
                audio_mime,
            )

        url = f"{GEMINI_BASE_URL}/interactions"
        last_error = "Неизвестная ошибка Interactions API"

        for idx, (key_id, api_key) in enumerate(keys_to_try):
            has_next_option = (idx + 1 < len(keys_to_try)) or has_flash_fallback
            max_retries = 0 if has_next_option else 1
            transient_retries = 0

            if key_id == "reserve" and idx > 0 and on_status:
                await on_status(t(ui_lang, "gemini_switch_reserve"))

            while True:
                payload, with_diarization = self._build_interaction_payload(
                    audio_bytes, audio_mime, mode
                )
                if on_status:
                    key_hint = t(ui_lang, "gemini_key_hint_reserve") if key_id == "reserve" else ""
                    suffix = t(ui_lang, "gemini_retry_simple") if transient_retries > 0 else ""
                    await on_status(
                        t(
                            ui_lang,
                            "gemini_tx_req",
                            model=TRANSCRIBE_MODEL_ID,
                            mode=mode,
                            key_hint=key_hint,
                            suffix=suffix,
                        )
                    )
                try:
                    resp = await self._post_with_wait_status(
                        url,
                        payload,
                        read_timeout=self.config.llm_timeout_seconds,
                        on_status=on_status,
                        api_key=api_key,
                        ui_lang=ui_lang,
                    )
                    if resp.status_code == 200:
                        resp_json = resp.json()
                        text = self._extract_interaction_text(
                            resp_json,
                            with_diarization=with_diarization,
                            speaker_prefix=t(ui_lang, "speaker_prefix"),
                        )
                        if not text:
                            logger.warning(
                                "Interactions API HTTP 200 без распознанного текста (%s, %s): %s",
                                mode,
                                key_id,
                                _summarize_payload_for_log(resp_json),
                            )
                            status_val = (
                                resp_json.get("status") if isinstance(resp_json, dict) else None
                            )
                            last_error = (
                                f"Модель вернула пустую расшифровку (status={status_val}). "
                                "Подробности структуры ответа записаны в journalctl."
                            )
                            break
                        self.registry.clear_cooldown(TRANSCRIBE_MODEL_ID, key_id)
                        return TranscriptionResult(
                            text=text,
                            model_label=f"{TRANSCRIBE_MODEL_ID} ({mode})",
                            fallback_used=False,
                            key_used=key_id,
                        )

                    status = resp.status_code
                    last_error = f"{key_id}: HTTP {status} {redact_secrets(resp.text[:300].strip())}"

                    # Если API отклонил исходный контейнер с HTTP 400 — перекодируем в WAV 16 кГц и повторяем
                    if status == 400 and not transcoded:
                        logger.warning(
                            "Interactions API вернул HTTP 400 для %s (%d байт): %s — пробую перекодировать в WAV",
                            audio_mime,
                            len(audio_bytes),
                            redact_secrets(resp.text[:200].strip()),
                        )
                        if on_status:
                            await on_status(t(ui_lang, "gemini_reencode_wav"))
                        audio_bytes, audio_mime = await convert_media_for_transcribe(
                            media_bytes, mime_type=mime_type
                        )
                        transcoded = True
                        continue

                    if status == 401:
                        self.registry.mark_key_cooldown(key_id, 21600)
                        break

                    if status in (403, 404):
                        self.registry.mark_cooldown(TRANSCRIBE_MODEL_ID, 21600, key_id=key_id)
                        break

                    if status in (429, 500, 502, 503, 504):
                        self.registry.mark_cooldown(TRANSCRIBE_MODEL_ID, 600, key_id=key_id)
                        if transient_retries < max_retries:
                            transient_retries += 1
                            await asyncio.sleep(2.0)
                            continue
                        break

                    # Прочий 4xx (например, невалидный запрос после перекодировки) — переход к следующему варианту
                    break
                except httpx.TimeoutException as exc:
                    last_error = f"{key_id}: {format_exc_brief(exc)}"
                    self.registry.mark_cooldown(TRANSCRIBE_MODEL_ID, 600, key_id=key_id)
                    if transient_retries < max_retries:
                        transient_retries += 1
                        await asyncio.sleep(2.0)
                        continue
                    break
                except httpx.HTTPError as exc:
                    last_error = f"{key_id}: {format_exc_brief(exc)}"
                    if transient_retries < max_retries:
                        transient_retries += 1
                        await asyncio.sleep(2.0)
                        continue
                    break

        raise RuntimeError(last_error)

    async def transcribe_dedicated(
        self,
        media_bytes: bytes,
        mime_type: str,
        is_video_note: bool,
        mode: str = "smart",
        on_status: StatusCallback | None = None,
        fallback_flash_selection: str | None = None,
        ignore_cooldown: bool = False,
        ui_lang: str = "ru",
    ) -> TranscriptionResult:
        if not media_bytes:
            raise RuntimeError("Скачанный из Telegram файл оказался пустым (0 байт).")

        fresh_keys = [
            pair
            for pair in self._api_keys
            if ignore_cooldown or not self.registry.is_on_cooldown(TRANSCRIBE_MODEL_ID, pair[0])
        ]

        # Если все доступные ключи для Transcribe 3.5 уже на cooldown и разрешён fallback — идём в Flash-Lite
        if not fresh_keys and fallback_flash_selection:
            logger.info(
                "Transcribe 3.5 на cooldown для всех ключей — автоматический переход на Flash-Lite (%s)",
                fallback_flash_selection,
            )
            if on_status:
                await on_status(t(ui_lang, "gemini_tx_paused"))
            return await self._fallback_to_flash(
                media_bytes=media_bytes,
                mime_type=mime_type,
                flash_selection=fallback_flash_selection,
                mode=mode,
                on_status=on_status,
                ui_lang=ui_lang,
            )

        keys_to_try = fresh_keys if fresh_keys else self._api_keys

        try:
            return await self._run_transcribe_dedicated_keys(
                media_bytes=media_bytes,
                mime_type=mime_type,
                is_video_note=is_video_note,
                mode=mode,
                on_status=on_status,
                keys_to_try=keys_to_try,
                has_flash_fallback=bool(fallback_flash_selection),
                ui_lang=ui_lang,
            )
        except Exception as exc:
            if not fallback_flash_selection:
                raise
            logger.warning(
                "Gemini 3.5 Transcribe (%s) недоступна (%s) — автоматический переход на Flash-Lite (%s)",
                mode,
                format_exc_brief(exc),
                fallback_flash_selection,
            )
            if on_status:
                await on_status(t(ui_lang, "gemini_tx_fallback"))
            return await self._fallback_to_flash(
                media_bytes=media_bytes,
                mime_type=mime_type,
                flash_selection=fallback_flash_selection,
                mode=mode,
                on_status=on_status,
                ui_lang=ui_lang,
            )

    async def summarize_text(
        self,
        transcript_text: str,
        flash_selection: str,
        on_status: StatusCallback | None = None,
        ui_lang: str = "ru",
    ) -> TranscriptionResult:
        parts = [{"text": f"{PROMPT_SUMMARY_TEXT}\n\n---\n{transcript_text}"}]
        return await self._call_flash_chain(flash_selection, parts, on_status, ui_lang=ui_lang)

    async def proofread_subtitles(
        self,
        raw_text: str,
        flash_selection: str,
        on_status: StatusCallback | None = None,
        ui_lang: str = "ru",
        with_summary: bool = False,
        chunk_max_chars: int = 10000,
    ) -> TranscriptionResult:
        chunks = split_text_for_proofreading(raw_text, max_chars=chunk_max_chars)
        if not chunks:
            raise RuntimeError("Субтитры YouTube оказались пустыми.")

        prompt = PROMPT_PROOFREAD_SUBTITLES
        vocab = self.get_vocabulary()
        if vocab:
            prompt = f"{prompt}\nУчитывай правильное написание терминов: {', '.join(vocab[:100])}."

        cleaned_parts: list[str] = []
        last_result: TranscriptionResult | None = None
        total = len(chunks)

        for idx, chunk in enumerate(chunks, start=1):
            if on_status:
                if total == 1:
                    await on_status(t(ui_lang, "yt_proofread_single"))
                else:
                    await on_status(t(ui_lang, "yt_proofread_chunk", part=idx, total=total))
            parts = [{"text": f"{prompt}\n\n---\n{chunk}"}]
            res = await self._call_flash_chain(
                flash_selection,
                parts,
                on_status=on_status if total == 1 else None,
                ui_lang=ui_lang,
                read_timeout_override=max(self.config.llm_timeout_seconds, 90.0),
            )
            cleaned_parts.append(res.text.strip())
            last_result = res

        combined_text = "\n\n".join(p for p in cleaned_parts if p).strip()
        if with_summary and combined_text:
            if on_status:
                await on_status(t(ui_lang, "reprocess_summary_status"))
            summary_res = await self.summarize_text(
                combined_text[:60000],
                flash_selection=flash_selection,
                on_status=None,
                ui_lang=ui_lang,
            )
            combined_text = f"{summary_res.text.strip()}\n\n---\n\n{combined_text}"

        assert last_result is not None
        return TranscriptionResult(
            text=combined_text,
            model_label=last_result.model_label,
            fallback_used=False,
            key_used=last_result.key_used,
        )

    async def transcribe_youtube_direct(
        self,
        youtube_url: str,
        flash_selection: str,
        on_status: StatusCallback | None = None,
        with_summary: bool = False,
        ui_lang: str = "ru",
    ) -> TranscriptionResult:
        """Прямая расшифровка публичного видео YouTube через Gemini API (fileData.fileUri)."""
        prompt = (
            PROMPT_TRANSCRIBE_YOUTUBE_DIRECT_SUMMARY
            if with_summary
            else PROMPT_TRANSCRIBE_YOUTUBE_DIRECT
        )
        vocab = self.get_vocabulary()
        if vocab:
            prompt = f"{prompt}\nУчитывай правильное написание терминов: {', '.join(vocab[:100])}."

        parts: list[dict[str, Any]] = [
            {"fileData": {"fileUri": youtube_url}},
            {"text": prompt},
        ]
        return await self._call_flash_chain(
            flash_selection,
            parts,
            on_status=on_status,
            fallback_used=True,
            ui_lang=ui_lang,
            read_timeout_override=max(self.config.llm_timeout_seconds, 120.0),
        )

    async def translate_text(
        self,
        transcript_text: str,
        target_lang: str,
        flash_selection: str,
        on_status: StatusCallback | None = None,
        ui_lang: str = "ru",
    ) -> TranscriptionResult:
        lang_info = translate_lang_info(target_lang)
        prompt = (
            f"Translate the following transcribed text naturally and accurately into {lang_info.prompt_name}. "
            "Preserve paragraph breaks, lists, and speaker labels if present. "
            "Do not add introductions, explanations, or comments — return ONLY the translated text."
        )
        parts = [{"text": f"{prompt}\n\n---\n{transcript_text}"}]
        return await self._call_flash_chain(flash_selection, parts, on_status, ui_lang=ui_lang)

    @staticmethod
    def _split_text_for_polish(text: str, max_chars: int = 8000) -> list[str]:
        cleaned = text.strip()
        if len(cleaned) <= max_chars:
            return [cleaned]
        paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        for para in paragraphs:
            if len(para) > max_chars:
                if current:
                    chunks.append("\n\n".join(current))
                    current = []
                    current_len = 0
                for start in range(0, len(para), max_chars):
                    chunks.append(para[start : start + max_chars])
                continue
            added_len = len(para) + (2 if current else 0)
            if current and current_len + added_len > max_chars:
                chunks.append("\n\n".join(current))
                current = [para]
                current_len = len(para)
            else:
                current.append(para)
                current_len += added_len
        if current:
            chunks.append("\n\n".join(current))
        return chunks or [cleaned]

    async def polish_transcript_text(
        self,
        raw_text: str,
        flash_selection: str,
        detected_lang: str | None = None,
        on_status: StatusCallback | None = None,
        ui_lang: str = "ru",
    ) -> TranscriptionResult:
        cleaned = raw_text.strip()
        if not cleaned:
            raise RuntimeError("Пустой текст для вычитки Flash-Lite.")
        vocab = self.get_vocabulary()
        prompt_lines = [PROMPT_POLISH_TRANSCRIPT]
        if detected_lang:
            prompt_lines.append(f"Original transcript language code: {detected_lang}.")
        if vocab:
            vocab_str = ", ".join(vocab[:150])
            prompt_lines.append(
                "Strictly verify and correct spelling of these custom vocabulary terms, "
                "acronyms, brands, and names when they appear (including phonetic distortions): "
                f"{vocab_str}."
            )
        prompt = "\n".join(prompt_lines)
        polish_chain = await self.registry.resolve_polish_chain(flash_selection)
        chunks = self._split_text_for_polish(cleaned)
        polished_parts: list[str] = []
        last_result: TranscriptionResult | None = None
        for chunk in chunks:
            parts = [{"text": f"{prompt}\n\n---\n{chunk}"}]
            res = await self._call_flash_chain(
                flash_selection,
                parts,
                on_status=on_status,
                ui_lang=ui_lang,
                chain_override=polish_chain,
            )
            last_result = res
            candidate = res.text.strip()
            orig_len = len("".join(chunk.split()))
            cand_len = len("".join(candidate.split()))
            if not candidate or (orig_len >= 100 and cand_len < int(orig_len * 0.45)):
                logger.warning(
                    "Flash-Lite proofreading output looked truncated (%d -> %d chars); keeping TinyASR chunk",
                    orig_len,
                    cand_len,
                )
                polished_parts.append(chunk)
            else:
                polished_parts.append(candidate)
        final_text = "\n\n".join(polished_parts).strip() or cleaned
        return TranscriptionResult(
            text=final_text,
            model_label=f"tinyasr + {last_result.model_label}" if last_result else "tinyasr",
            fallback_used=False,
            key_used=last_result.key_used if last_result else "local",
        )

    async def detect_text_language(
        self,
        text: str,
        flash_selection: str,
    ) -> str | None:
        """Быстрое уточнение ISO 639-1 кода языка текста через Flash-Lite (при неоднозначной латинице)."""
        sample = strip_speaker_labels(text)[:500].strip()
        if not sample:
            return None
        parts = [{"text": f"{PROMPT_DETECT_LANGUAGE}\n\n{sample}"}]
        try:
            res = await self._call_flash_chain(
                flash_selection,
                parts,
                on_status=None,
                max_output_tokens=32,
            )
        except Exception as exc:
            logger.debug("Не удалось уточнить язык текста через Flash-Lite: %s", format_exc_brief(exc))
            return None

        raw = (res.text or "").strip().lower()
        match = None
        for token in raw.replace("-", " ").replace("_", " ").split():
            cleaned = "".join(ch for ch in token if ch.isalpha())
            if len(cleaned) == 2:
                match = cleaned
                break
        if not match or match == "un":
            return None
        return match


def _is_thought_block(node: dict[str, Any]) -> bool:
    if node.get("thought") is True:
        return True
    node_type = str(node.get("type") or "").lower()
    return node_type in ("thought", "thinking", "thought_summary")


def _collect_interaction_texts(node: Any, out: list[str], from_root: bool = True) -> None:
    if isinstance(node, list):
        for item in node:
            _collect_interaction_texts(item, out, from_root=False)
        return

    if not isinstance(node, dict):
        return

    if _is_thought_block(node):
        return

    role = str(node.get("role") or "").lower()
    if role == "user":
        return

    if from_root:
        for key in _RESPONSE_CONTAINERS:
            if key in node:
                _collect_interaction_texts(node[key], out, from_root=False)
        return

    for text_key in ("text", "transcript", "transcription"):
        val = node.get(text_key)
        if isinstance(val, str) and val.strip():
            out.append(val.strip())
            return

    if "content" in node:
        content = node["content"]
        if isinstance(content, str) and content.strip():
            out.append(content.strip())
            return
        if isinstance(content, (dict, list)):
            _collect_interaction_texts(content, out, from_root=False)
            return

    for nested_key in (
        "parts",
        "outputs",
        "output",
        "steps",
        "segments",
        "alternatives",
        "items",
        "delta",
        "result",
        "message",
    ):
        if nested_key in node and nested_key not in _IGNORED_KEYS:
            _collect_interaction_texts(node[nested_key], out, from_root=False)


def _collect_annotation_blocks(
    node: Any,
    blocks: list[tuple[str, list[dict[str, Any]]]],
    inherited_text: str = "",
    from_root: bool = True,
) -> None:
    if isinstance(node, list):
        for item in node:
            _collect_annotation_blocks(item, blocks, inherited_text, from_root=False)
        return

    if not isinstance(node, dict) or _is_thought_block(node):
        return

    if str(node.get("role") or "").lower() == "user":
        return

    if from_root:
        root_text = str(node.get("output_text") or "")
        for key in _RESPONSE_CONTAINERS:
            if key in node:
                _collect_annotation_blocks(node[key], blocks, root_text, from_root=False)
        return

    block_text = inherited_text
    for text_key in ("text", "transcript", "transcription"):
        val = node.get(text_key)
        if isinstance(val, str) and val:
            block_text = val
            break

    anns = node.get("annotations")
    if isinstance(anns, list) and anns:
        dict_anns = [a for a in anns if isinstance(a, dict)]
        if dict_anns:
            blocks.append((block_text, dict_anns))

    for nested_key in (
        "content",
        "parts",
        "outputs",
        "output",
        "steps",
        "segments",
        "items",
        "result",
        "message",
    ):
        if nested_key in node and nested_key not in _IGNORED_KEYS:
            _collect_annotation_blocks(node[nested_key], blocks, block_text, from_root=False)


def _join_segments(words: list[str]) -> str:
    result = ""
    for seg in words:
        if not result:
            result = seg
        elif seg[0] in _PUNCT_NO_LEADING_SPACE:
            result += seg
        else:
            result += " " + seg
    return result


def _format_diarized_interaction(data: dict[str, Any], speaker_prefix: str = "Спикер") -> str:
    """
    Собирает диалог по репликам спикеров из аннотаций Interactions API.
    Если структура аннотаций отсутствует, возвращает пустую строку (сработает fallback на обычный текст).
    """
    blocks: list[tuple[str, list[dict[str, Any]]]] = []
    _collect_annotation_blocks(data, blocks, from_root=True)
    if not blocks:
        return ""

    turns: list[tuple[str, list[str]]] = []
    speaker_map: dict[str, str] = {}

    for block_text, annotations in blocks:
        for ann in annotations:
            word_info = ann.get("word_info") if isinstance(ann.get("word_info"), dict) else {}
            speech_meta = (
                ann.get("speech_metadata") if isinstance(ann.get("speech_metadata"), dict) else {}
            )
            speaker_raw = (
                ann.get("speaker")
                or ann.get("speaker_id")
                or ann.get("speaker_label")
                or ann.get("speaker_tag")
                or word_info.get("speaker")
                or word_info.get("speaker_id")
                or word_info.get("speaker_label")
                or speech_meta.get("speaker")
                or speech_meta.get("speaker_id")
            )
            if speaker_raw is None or str(speaker_raw).strip() == "":
                continue
            speaker_key = str(speaker_raw)
            if speaker_key not in speaker_map:
                speaker_map[speaker_key] = f"{speaker_prefix} {len(speaker_map) + 1}"
            label = speaker_map[speaker_key]

            start = ann.get("start_index")
            end = ann.get("end_index")
            if start is None:
                start = ann.get("start_char_index")
            if end is None:
                end = ann.get("end_char_index")

            if isinstance(start, int) and isinstance(end, int) and block_text:
                segment = block_text[start:end].strip()
            else:
                segment = str(
                    ann.get("text")
                    or word_info.get("word")
                    or word_info.get("text")
                    or speech_meta.get("text")
                    or ""
                ).strip()

            if not segment:
                continue

            if turns and turns[-1][0] == label:
                turns[-1][1].append(segment)
            else:
                turns.append((label, [segment]))

    if not turns:
        return ""

    return "\n\n".join(f"{speaker}:\n{_join_segments(words)}" for speaker, words in turns)
