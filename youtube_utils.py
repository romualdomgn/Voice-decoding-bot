from __future__ import annotations

import asyncio
from dataclasses import dataclass
import html
import json
import logging
import re
from typing import Any
import unicodedata
from urllib.parse import parse_qs, quote, urlsplit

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

_HASHTAG_RE = re.compile(r"(?<!\w)#[A-Za-zА-Яа-яЁё0-9_]*[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё0-9_]*")
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_OG_TITLE_RE = re.compile(
    r"""<meta[^>]+(?:property=["']og:title["']|name=["']title["'])[^>]+content=["']([^"']+)["']""",
    re.IGNORECASE,
)
_HTML_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_LINK_AUTHOR_RE = re.compile(
    r"""<link[^>]+itemprop=["']name["'][^>]+content=["']([^"']+)["']""",
    re.IGNORECASE,
)
_JSON_CHANNEL_RE = re.compile(r'"ownerChannelName"\s*:\s*"((?:[^"\\]|\\.)*)"')
_JSON_AUTHOR_RE = re.compile(r'"author"\s*:\s*"((?:[^"\\]|\\.)*)"')

MAX_FILENAME_STEM_CHARS = 90
MAX_FILENAME_STEM_BYTES = 180
MAX_CHANNEL_CHARS = 30
MAX_CHANNEL_BYTES = 60


@dataclass(frozen=True)
class YouTubeTranscriptResult:
    text: str
    language_code: str = ""
    is_generated: bool = False
    error: str | None = None


@dataclass(frozen=True)
class YouTubeMetadata:
    channel_name: str = ""
    title: str = ""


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


def _decode_json_string(raw: str) -> str:
    try:
        return str(json.loads(f'"{raw}"'))
    except Exception:
        return raw


def _parse_youtube_watch_html_metadata(html_text: str) -> YouTubeMetadata:
    title = ""
    m_og = _OG_TITLE_RE.search(html_text)
    if m_og:
        title = html.unescape(m_og.group(1)).strip()
    else:
        m_title = _HTML_TITLE_RE.search(html_text)
        if m_title:
            raw_title = html.unescape(m_title.group(1)).strip()
            if raw_title.endswith(" - YouTube"):
                raw_title = raw_title[: -len(" - YouTube")].strip()
            title = raw_title

    channel = ""
    for pat in (_JSON_CHANNEL_RE, _JSON_AUTHOR_RE):
        m_ch = pat.search(html_text)
        if m_ch:
            channel = html.unescape(_decode_json_string(m_ch.group(1))).strip()
            if channel:
                break
    if not channel:
        m_link = _LINK_AUTHOR_RE.search(html_text)
        if m_link:
            channel = html.unescape(m_link.group(1)).strip()

    return YouTubeMetadata(channel_name=channel, title=title)


async def _fetch_youtube_metadata_with_client(
    client: Any,
    video_id: str,
) -> YouTubeMetadata:
    canonical = f"https://www.youtube.com/watch?v={video_id}"
    oembed_url = f"https://www.youtube.com/oembed?url={quote(canonical, safe='')}&format=json"

    try:
        resp = await client.get(oembed_url)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict):
                author = str(data.get("author_name") or "").strip()
                title = str(data.get("title") or "").strip()
                if author or title:
                    return YouTubeMetadata(channel_name=author, title=title)
    except Exception as exc:
        logger.debug("YouTube oEmbed failed for %s: %s", video_id, redact_secrets(str(exc)[:140]))

    # Резервный вариант (например, если у ролика отключено встраивание и oEmbed вернул 401/403)
    try:
        resp = await client.get(
            canonical,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                ),
            },
        )
        if resp.status_code == 200 and resp.text:
            return _parse_youtube_watch_html_metadata(resp.text)
    except Exception as exc:
        logger.debug(
            "YouTube watch HTML metadata failed for %s: %s",
            video_id,
            redact_secrets(str(exc)[:140]),
        )

    return YouTubeMetadata()


async def fetch_youtube_metadata_async(
    video_id: str,
    proxy_url: str | None = None,
    http_client: Any | None = None,
) -> YouTubeMetadata:
    """
    Быстро получает имя канала и название видео YouTube через oEmbed (с откатом на HTML-метатеги).
    Никогда не выбрасывает исключений наружу — при сбое возвращает пустой YouTubeMetadata.
    """
    if http_client is not None:
        return await _fetch_youtube_metadata_with_client(http_client, video_id)

    try:
        import httpx
    except ImportError:
        return YouTubeMetadata()

    attempts: list[str | None] = [proxy_url, None] if proxy_url else [None]
    timeout = httpx.Timeout(connect=5.0, read=8.0, write=5.0, pool=5.0)

    for current_proxy in attempts:
        try:
            async with httpx.AsyncClient(
                proxy=current_proxy,
                timeout=timeout,
                follow_redirects=True,
            ) as client:
                meta = await _fetch_youtube_metadata_with_client(client, video_id)
                if meta.channel_name or meta.title:
                    return meta
        except Exception as exc:
            logger.debug(
                "YouTube metadata attempt failed for %s (%s)",
                video_id,
                type(exc).__name__,
            )

    return YouTubeMetadata()


def _is_word_char(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat.startswith("L") or cat.startswith("N")


def sanitize_filename_segment(text: str | None) -> str:
    """
    Очищает фрагмент имени файла для совместимости со всеми ФС (Windows, macOS, Linux, iOS, Android):
    удаляет эмодзи, хэштеги, управляющие символы и запрещённые спецсимволы (< > : " / \\ | ? * и т. п.),
    сохраняет буквы любых алфавитов, цифры, пробелы, дефисы и внутренние точки (например, 3.12).
    """
    if not text:
        return ""

    raw = unicodedata.normalize("NFC", html.unescape(str(text)))
    raw = _HASHTAG_RE.sub(" ", raw)
    # Тире внутри названия заменяем на пробел, чтобы не путать с разделителем «Канал - Название»
    raw = raw.replace("—", " ").replace("–", " ").replace("_", " ")

    chars: list[str] = []
    n = len(raw)
    for idx, ch in enumerate(raw):
        if _is_word_char(ch):
            chars.append(ch)
        elif ch.isspace():
            chars.append(" ")
        elif ch == "-":
            prev_ok = idx > 0 and _is_word_char(raw[idx - 1])
            next_ok = idx + 1 < n and _is_word_char(raw[idx + 1])
            # Сохраняем дефис внутри составных слов (Wi-Fi, Flash-Lite), одиночные тире превращаем в пробел
            chars.append("-" if (prev_ok and next_ok) else " ")
        elif ch == ".":
            prev_ok = idx > 0 and _is_word_char(raw[idx - 1])
            next_ok = idx + 1 < n and _is_word_char(raw[idx + 1])
            chars.append("." if (prev_ok and next_ok) else " ")
        else:
            # Все прочие спецсимволы, кавычки, слэши, скобки, эмодзи -> разделитель пробел
            chars.append(" ")

    cleaned = " ".join("".join(chars).split())
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    return cleaned.strip(" .-")


def _truncate_readable(text: str, max_chars: int, max_bytes: int) -> str:
    """
    Сокращает строку до max_chars символов и max_bytes байт UTF-8, стараясь резать по границе слова.
    """
    cleaned = text.strip(" .-")
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars and len(cleaned.encode("utf-8")) <= max_bytes:
        return cleaned

    # 1. Набираем целые слова, пока укладываемся в лимиты
    words = cleaned.split(" ")
    if len(words) > 1:
        kept: list[str] = []
        for word in words:
            candidate = " ".join([*kept, word])
            if len(candidate) <= max_chars and len(candidate.encode("utf-8")) <= max_bytes:
                kept.append(word)
            else:
                break
        if kept:
            return " ".join(kept).strip(" .-")

    # 2. Если даже первое слово длиннее лимита (например, CJK без пробелов), режем по символам
    out: list[str] = []
    byte_len = 0
    for ch in cleaned:
        ch_bytes = len(ch.encode("utf-8"))
        if len(out) + 1 > max_chars or byte_len + ch_bytes > max_bytes:
            break
        out.append(ch)
        byte_len += ch_bytes
    return "".join(out).strip(" .-")


def _guard_windows_reserved(stem: str) -> str:
    base_before_dot = stem.split(".", 1)[0].strip().upper()
    if base_before_dot in _WINDOWS_RESERVED_NAMES:
        return f"yt_{stem}"
    return stem


def format_youtube_filename_stem(
    channel_name: str | None = None,
    video_title: str | None = None,
    max_chars: int = MAX_FILENAME_STEM_CHARS,
    max_bytes: int = MAX_FILENAME_STEM_BYTES,
) -> str:
    """
    Формирует краткую, понятную и безопасную для всех ФС основу имени файла
    в формате «Имя канала - Название видео».
    """
    raw_channel = sanitize_filename_segment(channel_name)
    raw_title = sanitize_filename_segment(video_title)

    if raw_channel and raw_title:
        if raw_channel.casefold() == raw_title.casefold():
            stem = _truncate_readable(raw_title, max_chars=max_chars, max_bytes=max_bytes)
        else:
            channel = _truncate_readable(
                raw_channel,
                max_chars=min(MAX_CHANNEL_CHARS, max(12, max_chars // 3)),
                max_bytes=min(MAX_CHANNEL_BYTES, max(24, max_bytes // 3)),
            )
            sep = " - "
            rem_chars = max(20, max_chars - len(channel) - len(sep))
            rem_bytes = max(40, max_bytes - len(channel.encode("utf-8")) - len(sep))
            title = _truncate_readable(raw_title, max_chars=rem_chars, max_bytes=rem_bytes)
            stem = f"{channel}{sep}{title}" if title else channel
    elif raw_title:
        stem = _truncate_readable(raw_title, max_chars=max_chars, max_bytes=max_bytes)
    elif raw_channel:
        stem = _truncate_readable(raw_channel, max_chars=max_chars, max_bytes=max_bytes)
    else:
        return ""

    stem = stem.strip(" .-")
    if not stem:
        return ""
    return _guard_windows_reserved(stem)


def sanitize_filename_stem(
    raw_stem: str | None,
    max_chars: int = MAX_FILENAME_STEM_CHARS,
    max_bytes: int = MAX_FILENAME_STEM_BYTES,
) -> str:
    """Проверяет и нормализует уже собранную основу имени вида «Канал - Название»."""
    if not raw_stem:
        return ""
    if " - " in raw_stem:
        ch_part, title_part = raw_stem.split(" - ", 1)
        return format_youtube_filename_stem(
            channel_name=ch_part,
            video_title=title_part,
            max_chars=max_chars,
            max_bytes=max_bytes,
        )
    cleaned = sanitize_filename_segment(raw_stem)
    if not cleaned:
        return ""
    truncated = _truncate_readable(cleaned, max_chars=max_chars, max_bytes=max_bytes)
    return _guard_windows_reserved(truncated) if truncated else ""


def build_youtube_txt_payload(
    text: str,
    source_url: str | None = None,
    lang_suffix: str | None = None,
    fallback_id: str = "transcript",
    channel_name: str | None = None,
    video_title: str | None = None,
    source_title: str | None = None,
) -> tuple[str, bytes]:
    """
    Формирует имя файла («Имя канала - Название видео.txt») и UTF-8 содержимое .txt
    для выгрузки расшифровки YouTube. При отсутствии метаданных откатывается на youtube_<id>.txt.
    Возвращает (filename, payload_bytes).
    """
    cleaned_text = (text or "").strip()
    safe_suffix = re.sub(r"[^A-Za-z0-9_-]+", "", (lang_suffix or "").strip().lower())
    suffix_part = f"_{safe_suffix}" if safe_suffix else ""

    stem = ""
    if source_title:
        stem = sanitize_filename_stem(source_title)
    if not stem and (channel_name or video_title):
        stem = format_youtube_filename_stem(channel_name=channel_name, video_title=video_title)

    yt_match = extract_youtube_url(source_url) if source_url else None
    if yt_match is not None:
        video_id, canonical_url = yt_match
        base_name = stem or f"youtube_{video_id}"
        filename = f"{base_name}{suffix_part}.txt"
        content = f"{canonical_url}\n\n{cleaned_text}\n"
    else:
        safe_base = stem or (re.sub(r"[^A-Za-z0-9_-]+", "", fallback_id) or "transcript")
        filename = f"{safe_base}{suffix_part}.txt"
        content = f"{cleaned_text}\n"

    return filename, content.encode("utf-8")
