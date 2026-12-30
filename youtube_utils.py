from __future__ import annotations

import asyncio
from dataclasses import dataclass
import html
import logging
import re
from typing import Any
from urllib.parse import parse_qs, urlsplit

from log_security import redact_secrets

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "www.youtu.be",
    }
)
_TRAILING_PUNCT = ".,!?;:)]}>\"'"


@dataclass(frozen=True)
class YouTubeTranscriptResult:
    text: str
    language_code: str = ""
    is_generated: bool = False
    error: str | None = None


def extract_youtube_url(text: str | None) -> tuple[str, str] | None:
    """
    Находит первую валидную ссылку на YouTube-видео в тексте сообщения.
    Поддерживает форматы watch?v=, youtu.be/, /shorts/, /live/, /embed/.
    Возвращает (video_id, canonical_url) или None.
    """
    if not text:
        return None

    for match in _URL_RE.finditer(text):
        raw_url = match.group(0).rstrip(_TRAILING_PUNCT)
        try:
            parsed = urlsplit(raw_url)
        except Exception:
            continue

        host = (parsed.hostname or "").lower()
        if host not in _YOUTUBE_HOSTS:
            continue

        video_id: str | None = None
        path_parts = [p for p in parsed.path.split("/") if p]

        if host in ("youtu.be", "www.youtu.be"):
            if path_parts:
                video_id = path_parts[0]
        else:
            if path_parts and path_parts[0] == "watch":
                qs = parse_qs(parsed.query)
                vals = qs.get("v")
                if vals:
                    video_id = vals[0]
            elif len(path_parts) >= 2 and path_parts[0] in ("shorts", "live", "embed", "v"):
                video_id = path_parts[1]
            elif not path_parts:
                qs = parse_qs(parsed.query)
                vals = qs.get("v")
                if vals:
                    video_id = vals[0]

        if video_id and _VIDEO_ID_RE.match(video_id):
            return video_id, f"https://www.youtube.com/watch?v={video_id}"

    return None


def split_text_for_proofreading(text: str, max_chars: int = 10000) -> list[str]:
    """
    Разбивает длинный текст субтитров на части не длиннее max_chars по границам предложений
    или пробелов, чтобы при вычитке через Flash-Lite не упираться в лимит maxOutputTokens.
    """
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        end = min(start + max_chars, total_len)
        if end < total_len:
            search_from = start + int(max_chars * 0.7)
            best_split = -1
            for sep in (". ", "! ", "? "):
                idx = cleaned.rfind(sep, search_from, end)
                if idx != -1 and idx + 1 > best_split:
                    best_split = idx + 1
            if best_split == -1:
                space_idx = cleaned.rfind(" ", search_from, end)
                if space_idx > start:
                    best_split = space_idx
            if best_split > start:
                end = best_split

        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        start = end
        while start < total_len and cleaned[start].isspace():
            start += 1

    return chunks


def _base_lang(code: str | None) -> str:
    return (code or "").strip().lower().split("-", 1)[0].split("_", 1)[0]


def _select_best_transcript(
    transcripts: list[Any],
    preferred_langs: tuple[str, ...] = ("ru", "en"),
) -> Any | None:
    """
    Выбирает оптимальную дорожку субтитров в языке оригинала видео:
      1. Если есть автосубтитры (YouTube генерирует их по оригинальной речи ролика):
         - при нескольких автодорожках (например, auto-dubbing) выбираем с учётом preferred_langs;
         - сначала ищем ручные субтитры на том же языке, что и оригинальная автодорожка;
         - если ручные субтитры есть только на другом языке (например, перевод на en для ru-видео),
           берём оригинальные автосубтитры, чтобы не подменять язык оригинала чужим переводом.
      2. Если автосубтитров нет (только ручные дорожки):
         - выбираем дорожку по приоритету preferred_langs, иначе первую доступную.
    """
    if not transcripts:
        return None

    manual = [tr for tr in transcripts if not bool(getattr(tr, "is_generated", False))]
    generated = [tr for tr in transcripts if bool(getattr(tr, "is_generated", False))]
    pref_bases = list(dict.fromkeys(_base_lang(code) for code in preferred_langs if code))

    def _pick_by_pref(items: list[Any]) -> Any:
        for pref in pref_bases:
            for tr in items:
                if _base_lang(getattr(tr, "language_code", "")) == pref:
                    return tr
        return items[0]

    if generated:
        primary_gen = _pick_by_pref(generated)
        gen_exact = str(getattr(primary_gen, "language_code", "") or "").lower()
        gen_base = _base_lang(gen_exact)

        for tr in manual:
            if str(getattr(tr, "language_code", "") or "").lower() == gen_exact:
                return tr
        for tr in manual:
            if _base_lang(getattr(tr, "language_code", "")) == gen_base:
                return tr

        return primary_gen

    if manual:
        return _pick_by_pref(manual)

    return transcripts[0]


def _snippets_to_clean_text(raw_snippets: Any) -> str:
    parts: list[str] = []
    for item in raw_snippets or ():
        if isinstance(item, dict):
            val = item.get("text")
        else:
            val = getattr(item, "text", None)
        if not isinstance(val, str):
            continue
        cleaned = " ".join(html.unescape(val).split()).strip()
        if cleaned:
            parts.append(cleaned)
    return " ".join(parts).strip()


def _fetch_transcript_once(
    video_id: str,
    proxy_url: str | None,
    preferred_langs: tuple[str, ...],
) -> YouTubeTranscriptResult:
    from youtube_transcript_api import YouTubeTranscriptApi

    # Совместимость с youtube-transcript-api >= 1.0 (экземпляр с http_client и .list())
    # и более ранними версиями 0.6.x (класс-метод .list_transcripts()).
    if hasattr(YouTubeTranscriptApi, "list_transcripts"):
        proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else None
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id, proxies=proxies)
    else:
        http_client = None
        if proxy_url:
            import requests

            http_client = requests.Session()
            http_client.proxies = {"http": proxy_url, "https": proxy_url}
        api = YouTubeTranscriptApi(http_client=http_client)
        transcript_list = api.list(video_id)

    transcripts = list(transcript_list)
    selected = _select_best_transcript(transcripts, preferred_langs=preferred_langs)
    if selected is None:
        return YouTubeTranscriptResult(text="", error="no_transcript_tracks")

    tracks_summary = ", ".join(
        f"{getattr(tr, 'language_code', '?')}({'auto' if getattr(tr, 'is_generated', False) else 'manual'})"
        for tr in transcripts[:12]
    )
    logger.info(
        "YouTube %s: дорожки=[%s] -> выбрана %s (generated=%s)",
        video_id,
        tracks_summary,
        getattr(selected, "language_code", "?"),
        bool(getattr(selected, "is_generated", False)),
    )

    raw_snippets = selected.fetch()
    text = _snippets_to_clean_text(raw_snippets)
    if sum(1 for ch in text if ch.isalnum()) < 5:
        return YouTubeTranscriptResult(text="", error="empty_transcript")

    return YouTubeTranscriptResult(
        text=text,
        language_code=str(getattr(selected, "language_code", "") or ""),
        is_generated=bool(getattr(selected, "is_generated", False)),
        error=None,
    )


def fetch_youtube_transcript(
    video_id: str,
    proxy_url: str | None = None,
    preferred_langs: tuple[str, ...] = ("ru", "en"),
) -> YouTubeTranscriptResult:
    """
    Получает субтитры YouTube без скачивания видео на диск.
    При наличии proxy_url сначала пробует через прокси (например, локальный WARP SOCKS5),
    а при сетевой ошибке/блокировке прокси делает одну быструю попытку напрямую.
    Никогда не выбрасывает исключение наружу — при недоступности возвращает пустой text и описание error,
    чтобы бот автоматически откатился на прямой запрос в Gemini API.
    """
    try:
        import youtube_transcript_api  # noqa: F401
    except ImportError:
        logger.warning(
            "Библиотека youtube-transcript-api не установлена — использую прямой откат на Gemini API."
        )
        return YouTubeTranscriptResult(text="", error="youtube_transcript_api_not_installed")

    attempts: list[str | None] = [proxy_url, None] if proxy_url else [None]
    last_error = "unavailable"

    for idx, current_proxy in enumerate(attempts):
        try:
            res = _fetch_transcript_once(
                video_id=video_id,
                proxy_url=current_proxy,
                preferred_langs=preferred_langs,
            )
            if res.text:
                return res
            last_error = res.error or "empty_transcript"
            if last_error in ("no_transcript_tracks", "empty_transcript"):
                break
        except Exception as exc:
            exc_name = type(exc).__name__
            last_error = f"{exc_name}: {redact_secrets(str(exc)[:180])}"
            if exc_name in (
                "TranscriptsDisabled",
                "NoTranscriptFound",
                "VideoUnavailable",
                "InvalidVideoId",
                "AgeRestricted",
                "VideoUnplayable",
            ):
                break
            if idx + 1 < len(attempts):
                logger.info(
                    "YouTube субтитры через прокси не получены (%s) — пробую прямое подключение",
                    exc_name,
                )
                continue
            break

    return YouTubeTranscriptResult(text="", error=last_error)


async def fetch_youtube_transcript_async(
    video_id: str,
    proxy_url: str | None = None,
    preferred_langs: tuple[str, ...] = ("ru", "en"),
) -> YouTubeTranscriptResult:
    """Асинхронная обёртка над fetch_youtube_transcript (не блокирует event loop)."""
    return await asyncio.to_thread(
        fetch_youtube_transcript,
        video_id,
        proxy_url,
        preferred_langs,
    )


def build_youtube_txt_payload(
    text: str,
    source_url: str | None = None,
    lang_suffix: str | None = None,
    fallback_id: str = "transcript",
) -> tuple[str, bytes]:
    """
    Формирует имя файла и UTF-8 содержимое .txt для выгрузки расшифровки YouTube.
    Возвращает (filename, payload_bytes).
    """
    cleaned_text = (text or "").strip()
    safe_suffix = re.sub(r"[^A-Za-z0-9_-]+", "", (lang_suffix or "").strip().lower())
    suffix_part = f"_{safe_suffix}" if safe_suffix else ""

    yt_match = extract_youtube_url(source_url) if source_url else None
    if yt_match is not None:
        video_id, canonical_url = yt_match
        filename = f"youtube_{video_id}{suffix_part}.txt"
        content = f"{canonical_url}\n\n{cleaned_text}\n"
    else:
        safe_base = re.sub(r"[^A-Za-z0-9_-]+", "", fallback_id) or "transcript"
        filename = f"{safe_base}{suffix_part}.txt"
        content = f"{cleaned_text}\n"

    return filename, content.encode("utf-8")
