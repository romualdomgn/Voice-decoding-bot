from __future__ import annotations

import asyncio
import io
import logging
from pathlib import Path
import re
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware, Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatAction, ChatType, ParseMode
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.filters import Command
from aiogram.types import (
    BotCommand,
    BotCommandScopeChat,
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    LinkPreviewOptions,
    Message,
    ReplyKeyboardMarkup,
    ReplyKeyboardRemove,
    TelegramObject,
)

from config import Config, load_config
from gemini_client import GeminiHybridClient, TranscriptionResult, format_exc_brief
from i18n import (
    ENGINE_LABELS_BY_LANG,
    TRANSLATE_LANGUAGES,
    UI_LANGUAGES,
    detect_language_heuristic,
    engine_label,
    needs_llm_language_check,
    normalize_translate_lang,
    normalize_ui_lang,
    t,
    translate_button_label,
    translate_lang_info,
    ui_lang_label,
)
from log_security import install_log_redaction
from mtproto_downloader import MtprotoMediaDownloader, is_cryptg_active
from network import create_custom_session
from storage import (
    DeletedUserUndo,
    DynamicUser,
    MAX_VOCABULARY_TERMS,
    Storage,
    TranscriptionStats,
    UserPrefs,
    UserTranscriptionStat,
)
from tinyasr_client import TinyAsrClient
from version_info import AppVersion, STATE_FILENAME, resolve_app_version
from youtube_utils import (
    build_youtube_txt_payload,
    extract_youtube_url,
    fetch_youtube_metadata_async,
    fetch_youtube_transcript_async,
    format_youtube_filename_stem,
)

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
install_log_redaction(fmt=LOG_FORMAT)
logger = logging.getLogger("voice_decoding_bot")

MAX_TELEGRAM_DOWNLOAD_BYTES = 20 * 1024 * 1024  # 20 МБ (лимит Telegram Bot API)
MODELS_PER_PAGE = 8
USERS_PER_PAGE = 8
USERS_STATS_PER_PAGE = 15
ACCESS_REQUEST_COOLDOWN_SECONDS = 3600.0  # не спамим админу чаще раза в час с одного ID

ENGINE_LABELS: dict[str, str] = ENGINE_LABELS_BY_LANG["ru"]

MODEL_BUTTON_TEXTS = frozenset({t(u.code, "kb_model") for u in UI_LANGUAGES})
STATUS_BUTTON_TEXTS = frozenset({t(u.code, "kb_status") for u in UI_LANGUAGES})
SETTINGS_BUTTON_TEXTS = frozenset({t(u.code, "kb_settings") for u in UI_LANGUAGES})
MANUAL_BUTTON_TEXTS = frozenset(
    {t(u.code, "kb_manual") for u in UI_LANGUAGES}
    | {
        "📖 User's manual",
        "Руководство пользователя",
        "User’s manual",
        "User's manual",
    }
)
ABOUT_BUTTON_TEXTS = frozenset(
    {t(u.code, "kb_about") for u in UI_LANGUAGES}
    | {
        "О приложении",
        "About app",
    }
)


def build_main_keyboard(ui_lang: str = "ru") -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [
                KeyboardButton(text=t(ui_lang, "kb_model")),
                KeyboardButton(text=t(ui_lang, "kb_status")),
            ],
            [
                KeyboardButton(text=t(ui_lang, "kb_settings")),
                KeyboardButton(text=t(ui_lang, "kb_about")),
            ],
            [
                KeyboardButton(text=t(ui_lang, "kb_manual")),
            ],
        ],
        resize_keyboard=True,
    )


MAIN_KEYBOARD = build_main_keyboard("ru")


def build_bot_commands(ui_lang: str = "ru", is_admin: bool = False) -> list[BotCommand]:
    commands = [
        BotCommand(command="start", description=t(ui_lang, "cmd_start_desc")),
        BotCommand(command="model", description=t(ui_lang, "cmd_model_desc")),
        BotCommand(command="settings", description=t(ui_lang, "cmd_settings_desc")),
        BotCommand(command="status", description=t(ui_lang, "cmd_status_desc")),
        BotCommand(command="manual", description=t(ui_lang, "cmd_manual_desc")),
        BotCommand(command="about", description=t(ui_lang, "cmd_about_desc")),
    ]
    if is_admin:
        commands.extend(
            [
                BotCommand(command="users", description=t(ui_lang, "cmd_users_desc")),
                BotCommand(command="vocab", description=t(ui_lang, "cmd_vocab_desc")),
            ]
        )
    return commands


def build_manual_text(ui_lang: str = "ru") -> str:
    return t(normalize_ui_lang(ui_lang), "manual_text")


def build_about_text(ui_lang: str = "ru", app_version: AppVersion | None = None) -> str:
    version_footer = (
        app_version.format_footer()
        if app_version is not None
        else resolve_app_version().format_footer()
    )
    return t(normalize_ui_lang(ui_lang), "about_text_html", version_footer=version_footer)


def parse_user_add_input(raw: str) -> tuple[int, str]:
    """Разбирает строку вида '123456789 Иван' -> (123456789, 'Иван')."""
    text = raw.strip()
    if not text:
        raise ValueError("Укажите числовой Telegram ID (например: 123456789 Иван).")
    parts = text.split(maxsplit=1)
    id_part = parts[0].strip()
    if not id_part.isdigit():
        raise ValueError(
            f"Некорректный Telegram ID: {id_part!r}. Укажите положительное целое число."
        )
    user_id = int(id_part)
    if user_id <= 0:
        raise ValueError("Telegram ID должен быть положительным числом.")
    note = parts[1].strip()[:100] if len(parts) > 1 else ""
    return user_id, note


def parse_user_index_input(raw: str) -> int:
    """Разбирает порядковый номер пользователя вида '5', '№5', '№ 5', '#5', '5.' -> 5."""
    text = raw.strip()
    if not text:
        raise ValueError("Укажите порядковый номер пользователя (например: 5 или №5).")
    cleaned = re.sub(r"^(?:№|#|n|no\.?|номер)\s*", "", text, flags=re.IGNORECASE)
    cleaned = cleaned.rstrip(".").strip()
    if not cleaned.isdigit():
        raise ValueError(
            f"Некорректный порядковый номер: {text!r}. Укажите число, например: 5 или №5."
        )
    idx = int(cleaned)
    if idx <= 0:
        raise ValueError("Порядковый номер должен быть положительным числом (начиная с 1).")
    return idx


def parse_vocab_terms(raw: str) -> list[str]:
    """Разбирает список терминов, разделённых запятыми, точками с запятой или переносами строк."""
    items = re.split(r"[,;\n]+", raw)
    return [" ".join(item.strip().split()) for item in items if item.strip()]


def build_unauthorized_message(
    user_id: int | None,
    request_sent: bool = False,
    ui_lang: str = "ru",
) -> str:
    id_block = t(ui_lang, "unauth_id_block", user_id=user_id) if user_id is not None else ""
    action_line = t(ui_lang, "unauth_sent") if request_sent else t(ui_lang, "unauth_contact")
    return t(ui_lang, "unauth_body", action_line=action_line, id_block=id_block)


def build_access_request_message(
    user_id: int,
    display_name: str = "",
    username: str = "",
    ui_lang: str = "ru",
) -> str:
    lines = [
        t(ui_lang, "req_title"),
        "",
        f"• Telegram ID: {user_id}",
    ]
    if display_name.strip():
        lines.append(t(ui_lang, "req_name", name=display_name.strip()))
    if username.strip():
        lines.append(f"• Username: @{username.strip().lstrip('@')}")
    return "\n".join(lines)


def build_access_request_keyboard(user_id: int, ui_lang: str = "ru") -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=t(ui_lang, "req_approve_btn"),
                    callback_data=f"req:approve:{user_id}",
                ),
                InlineKeyboardButton(
                    text=t(ui_lang, "req_deny_btn"),
                    callback_data=f"req:deny:{user_id}",
                ),
            ]
        ]
    )


def _extract_user_display_name(user: Any) -> str:
    if user is None:
        return ""
    full_name = getattr(user, "full_name", None)
    if isinstance(full_name, str) and full_name.strip():
        return full_name.strip()
    parts = [
        str(getattr(user, attr, "") or "").strip()
        for attr in ("first_name", "last_name")
    ]
    return " ".join(p for p in parts if p)


def _format_user_profile_label(user: Any) -> str:
    name = _extract_user_display_name(user)
    username = str(getattr(user, "username", "") or "").strip().lstrip("@")
    if name and username:
        return f"{name} (@{username})"[:100]
    if name:
        return name[:100]
    if username:
        return f"@{username}"[:100]
    return ""


def _guess_user_ui_lang(user: Any) -> str:
    del user
    return "ru"


class AccessMiddleware(BaseMiddleware):
    def __init__(self, config: Config, storage: Storage) -> None:
        self.config = config
        self.storage = storage

    async def _notify_admins_access_request(
        self,
        bot: Bot | None,
        user: Any,
    ) -> bool:
        if bot is None or user is None or not self.config.admin_ids:
            return False

        display_name = _extract_user_display_name(user)
        username = str(getattr(user, "username", "") or "").strip()
        should_notify = self.storage.register_access_request(
            user_id=user.id,
            display_name=display_name,
            username=username,
            cooldown_seconds=ACCESS_REQUEST_COOLDOWN_SECONDS,
        )
        if not should_notify:
            return False

        notified_any = False

        for admin_id in sorted(self.config.admin_ids):
            admin_prefs = self.storage.get_user_prefs(
                admin_id, self.config.default_engine, self.config.gemini_models
            )
            admin_lang = normalize_ui_lang(admin_prefs.ui_lang)
            text = build_access_request_message(
                user_id=user.id,
                display_name=display_name,
                username=username,
                ui_lang=admin_lang,
            )
            kb = build_access_request_keyboard(user.id, ui_lang=admin_lang)
            try:
                await bot.send_message(
                    chat_id=admin_id,
                    text=text,
                    reply_markup=kb,
                    disable_notification=True,
                    parse_mode=None,
                )
                notified_any = True
            except Exception as exc:
                logger.warning(
                    "Не удалось отправить запрос доступа админу %s: %s",
                    admin_id,
                    format_exc_brief(exc),
                )
        return notified_any

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user = data.get("event_from_user")
        if user is None and isinstance(event, (Message, CallbackQuery)):
            user = event.from_user

        chat = data.get("event_chat")
        if chat is None and isinstance(event, Message):
            chat = event.chat

        is_allowed = bool(
            user
            and (
                user.id in self.config.allowed_ids
                or self.storage.is_dynamic_user(user.id)
            )
        )

        if not is_allowed:
            guest_lang = _guess_user_ui_lang(user)
            if isinstance(event, CallbackQuery):
                await event.answer(
                    t(guest_lang, "unauth_cb"),
                    show_alert=True,
                )
            elif isinstance(event, Message) and chat and chat.type == ChatType.PRIVATE:
                logger.info(
                    "Отказ в доступе неавторизованному пользователю id=%s",
                    user.id if user else None,
                )
                bot = data.get("bot") or getattr(event, "bot", None)
                notified = await self._notify_admins_access_request(bot, user)
                req = self.storage.get_access_request(user.id) if user else None
                has_pending = bool(req is not None and req.status == "pending")
                await event.answer(
                    build_unauthorized_message(
                        user.id if user else None,
                        request_sent=notified or has_pending,
                        ui_lang=guest_lang,
                    ),
                    reply_markup=ReplyKeyboardRemove(),
                    disable_notification=True,
                    parse_mode=None,
                )
            return None

        if chat and chat.type != ChatType.PRIVATE:
            return None

        data["is_admin"] = bool(user and user.id in self.config.admin_ids)
        return await handler(event, data)


class StatusTracker:
    """Односообщенный живой статус обработки (из AI_LLM_Telegram_bot.md)."""

    def __init__(self, bot: Bot, chat_id: int) -> None:
        self._bot = bot
        self._chat_id = chat_id
        self._lock = asyncio.Lock()
        self._lines: list[str] = []
        self._msg: Message | None = None
        self._typing_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        async def _typing_loop() -> None:
            while True:
                try:
                    await self._bot.send_chat_action(self._chat_id, ChatAction.TYPING)
                except Exception:
                    pass
                await asyncio.sleep(4.0)

        self._typing_task = asyncio.create_task(_typing_loop())

    async def emit(self, text: str) -> None:
        async with self._lock:
            if (
                (text.startswith("⏳") and self._lines and self._lines[-1].startswith("⏳"))
                or (text.startswith("📥") and self._lines and self._lines[-1].startswith("📥"))
                or (text.startswith("✨") and self._lines and self._lines[-1].startswith("✨"))
            ):
                self._lines[-1] = text
            else:
                self._lines.append(text)

            rendered = "\n".join(self._lines)
            while len(rendered) > 3800 and len(self._lines) > 1:
                self._lines.pop(0)
                rendered = "\n".join(self._lines)

            try:
                if self._msg is None:
                    self._msg = await self._bot.send_message(
                        self._chat_id,
                        rendered,
                        disable_notification=True,
                        parse_mode=None,
                    )
                else:
                    await self._msg.edit_text(rendered, parse_mode=None)
            except TelegramRetryAfter:
                pass
            except TelegramBadRequest:
                pass
            except Exception as exc:
                logger.debug("StatusTracker emit skipped: %s", format_exc_brief(exc))

    async def cleanup(self) -> None:
        if self._typing_task:
            self._typing_task.cancel()
            try:
                await self._typing_task
            except asyncio.CancelledError:
                pass
        async with self._lock:
            if self._msg is not None:
                try:
                    await self._msg.delete()
                except Exception:
                    pass
                self._msg = None


def build_settings_menu(prefs: UserPrefs) -> tuple[str, InlineKeyboardMarkup]:
    lang = normalize_ui_lang(prefs.ui_lang)
    ui_lbl = ui_lang_label(lang)
    tr_lbl = translate_lang_info(prefs.translate_lang).label
    text = t(lang, "settings_text", ui_lang=ui_lbl, translate_lang=tr_lbl)
    kb = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=t(lang, "settings_ui_btn", ui_lang=ui_lbl),
                    callback_data="set:ui_menu",
                )
            ],
            [
                InlineKeyboardButton(
                    text=t(lang, "settings_tr_btn", translate_lang=tr_lbl),
                    callback_data="set:tr_menu",
                )
            ],
        ]
    )
    return text, kb


def build_ui_lang_menu(prefs: UserPrefs) -> tuple[str, InlineKeyboardMarkup]:
    lang = normalize_ui_lang(prefs.ui_lang)
    text = t(lang, "settings_ui_menu_text", ui_lang=ui_lang_label(lang))
    rows: list[list[InlineKeyboardButton]] = []
    pair: list[InlineKeyboardButton] = []
    for item in UI_LANGUAGES:
        mark = "✅ " if lang == item.code else ""
        pair.append(
            InlineKeyboardButton(
                text=f"{mark}{item.label}",
                callback_data=f"set:ui:{item.code}",
            )
        )
        if len(pair) == 2:
            rows.append(pair)
            pair = []
    if pair:
        rows.append(pair)
    rows.append([InlineKeyboardButton(text=t(lang, "back_btn"), callback_data="set:root")])
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


def build_translate_lang_menu(prefs: UserPrefs) -> tuple[str, InlineKeyboardMarkup]:
    lang = normalize_ui_lang(prefs.ui_lang)
    tr_code = normalize_translate_lang(prefs.translate_lang)
    text = t(lang, "settings_tr_menu_text", translate_lang=translate_lang_info(tr_code).label)
    rows: list[list[InlineKeyboardButton]] = []
    pair: list[InlineKeyboardButton] = []
    for item in TRANSLATE_LANGUAGES:
        mark = "✅ " if tr_code == item.code else ""
        pair.append(
            InlineKeyboardButton(
                text=f"{mark}{item.label}",
                callback_data=f"set:tr:{item.code}",
            )
        )
        if len(pair) == 2:
            rows.append(pair)
            pair = []
    if pair:
        rows.append(pair)
    rows.append([InlineKeyboardButton(text=t(lang, "back_btn"), callback_data="set:root")])
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


def build_status_text(
    prefs: UserPrefs,
    chain: list[str],
    stats: TranscriptionStats,
    config: Config,
    cooldowns: dict[str, int],
    is_admin: bool,
    vocab_count: int | None = None,
    dynamic_users_count: int = 0,
    total_users_count: int | None = None,
    tinyasr_status: str | None = None,
) -> str:
    lang = normalize_ui_lang(prefs.ui_lang)
    effective_total_users = (
        len(config.allowed_ids) + dynamic_users_count
        if total_users_count is None
        else total_users_count
    )
    stats_lines = [
        t(lang, "status_stats_header"),
        t(lang, "status_total", total=stats.total_count),
        t(lang, "status_audio", audio=stats.audio_count),
        t(lang, "status_video", video=stats.video_count),
        t(lang, "status_users_count", count=effective_total_users),
    ]
    if not is_admin:
        return "\n".join(stats_lines)

    effective_vocab = len(config.custom_vocabulary) if vocab_count is None else vocab_count
    fallback_label = (
        t(lang, "status_fallback_label")
        if prefs.engine.startswith("transcribe")
        else t(lang, "status_flash_label")
    )
    cd_str = ", ".join(f"{k} ({v}с)" if lang == "ru" else f"{k} ({v}s)" for k, v in cooldowns.items()) or t(lang, "none_word")
    reserve_str = (
        t(lang, "status_reserve_set")
        if config.gemini_api_key_reserve
        else t(lang, "status_reserve_unset")
    )
    if config.has_mtproto:
        cryptg_val = t(lang, "yes_word") if is_cryptg_active() else t(lang, "no_word")
        mtproto_str = (
            f"{t(lang, 'status_reserve_set')} "
            f"({config.mtproto_download_workers} пот., cryptg: {cryptg_val})"
            if lang == "ru"
            else f"{t(lang, 'status_reserve_set')} "
            f"({config.mtproto_download_workers} workers, cryptg: {cryptg_val})"
        )
    else:
        mtproto_str = t(lang, "status_reserve_unset")
    tg_proxy_val = t(lang, "yes_word") if config.telegram_proxy else t(lang, "status_tg_direct")
    gemini_proxy_val = t(lang, "yes_word") if config.gemini_proxy else t(lang, "no_word")

    lines = [
        t(lang, "status_bot_header"),
        t(lang, "status_mode", engine=engine_label(lang, prefs.engine)),
        f"• {fallback_label}: {prefs.flash_model}",
        t(lang, "status_chain", chain=" → ".join(chain[:4])),
        t(lang, "status_vocab", count=effective_vocab),
        "",
        *stats_lines,
        "",
        t(lang, "status_admin_header"),
        t(
            lang,
            "status_allowed_ids",
            total=effective_total_users,
            env_count=len(config.allowed_ids),
            dyn_count=dynamic_users_count,
            admin_count=len(config.admin_ids),
        ),
        t(lang, "status_reserve_key", status=reserve_str),
        t(lang, "status_mtproto", status=mtproto_str),
        *([t(lang, "status_tinyasr", status=tinyasr_status)] if tinyasr_status is not None else []),
        t(lang, "status_tg_proxy", value=tg_proxy_val),
        t(lang, "status_gemini_proxy", value=gemini_proxy_val),
        t(lang, "status_cooldown", value=cd_str),
        t(lang, "status_manage_hint"),
    ]
    return "\n".join(lines)


def build_users_menu(
    config: Config,
    dynamic_users: list[DynamicUser],
    page: int = 0,
    last_undo: DeletedUserUndo | None = None,
    ui_lang: str = "ru",
) -> tuple[str, InlineKeyboardMarkup]:
    lang = normalize_ui_lang(ui_lang)
    total_pages = max(1, (len(dynamic_users) + USERS_PER_PAGE - 1) // USERS_PER_PAGE)
    page = max(0, min(page, total_pages - 1))

    none_str = t(lang, "none_word")
    env_admins = ", ".join(str(uid) for uid in sorted(config.admin_ids)) or none_str
    env_users_only = sorted(config.user_ids - config.admin_ids)
    env_users_str = ", ".join(str(uid) for uid in env_users_only) or none_str

    lines = [
        t(lang, "users_title"),
        "",
        t(lang, "users_env_admins", value=env_admins),
        t(lang, "users_env_users", value=env_users_str),
        "",
        t(lang, "users_added_header", count=len(dynamic_users)),
    ]

    start = page * USERS_PER_PAGE
    page_items = dynamic_users[start : start + USERS_PER_PAGE]
    if page_items:
        for idx, item in enumerate(page_items, start=start + 1):
            note_suffix = f" — {item.note}" if item.note else ""
            lines.append(f"{idx}. {item.user_id}{note_suffix}")
    else:
        lines.append(t(lang, "users_empty_item"))

    rows: list[list[InlineKeyboardButton]] = [
        [InlineKeyboardButton(text=t(lang, "users_add_btn"), callback_data="usr:add")]
    ]

    if dynamic_users:
        rows.append(
            [InlineKeyboardButton(text=t(lang, "users_del_btn"), callback_data="usr:delmode")]
        )

    rows.append([InlineKeyboardButton(text=t(lang, "users_stats_btn"), callback_data="usr:stats:0")])

    if last_undo is not None:
        rows.append(
            [
                InlineKeyboardButton(
                    text=t(lang, "users_undo_btn"),
                    callback_data=f"usr:undo:menu:{last_undo.undo_id}",
                )
            ]
        )

    if total_pages > 1:
        nav: list[InlineKeyboardButton] = []
        if page > 0:
            nav.append(InlineKeyboardButton(text="⬅️", callback_data=f"usr:list:{page - 1}"))
        nav.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="mdl:noop"))
        if page + 1 < total_pages:
            nav.append(InlineKeyboardButton(text="➡️", callback_data=f"usr:list:{page + 1}"))
        rows.append(nav)

    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


def build_users_stats_menu(
    config: Config,
    dynamic_users: list[DynamicUser],
    user_stats: list[UserTranscriptionStat],
    page: int = 0,
    ui_lang: str = "ru",
) -> tuple[str, InlineKeyboardMarkup]:
    lang = normalize_ui_lang(ui_lang)
    dyn_map = {u.user_id: u.note for u in dynamic_users}
    stat_map = {s.user_id: s for s in user_stats}
    active_ids = config.allowed_ids | set(dyn_map.keys())
    all_ids = active_ids | set(stat_map.keys())

    entries: list[tuple[int, int, int, int, str]] = []
    sum_audio = 0
    sum_video = 0
    removed_tag_text = t(lang, "users_stats_removed_tag")

    for uid in all_ids:
        st = stat_map.get(uid)
        audio = st.audio_count if st else 0
        video = st.video_count if st else 0
        total = audio + video
        sum_audio += audio
        sum_video += video

        name = dyn_map.get(uid, "").strip() or (st.display_name.strip() if st else "")
        prefix = "👑 " if uid in config.admin_ids else ""
        removed_tag = removed_tag_text if uid not in active_ids else ""
        label = f"{prefix}{uid} — {name}{removed_tag}" if name else f"{prefix}{uid}{removed_tag}"
        entries.append((total, audio, video, uid, label))

    entries.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))

    total_pages = max(1, (len(entries) + USERS_STATS_PER_PAGE - 1) // USERS_STATS_PER_PAGE)
    page = max(0, min(page, total_pages - 1))

    lines = [
        t(lang, "users_stats_title"),
        "",
        t(lang, "users_stats_active", count=len(active_ids)),
        t(lang, "users_stats_totals", total=sum_audio + sum_video, audio=sum_audio, video=sum_video),
        "",
    ]

    start = page * USERS_STATS_PER_PAGE
    page_items = entries[start : start + USERS_STATS_PER_PAGE]
    if page_items:
        for idx, (total, audio, video, _, label) in enumerate(page_items, start=start + 1):
            lines.append(
                t(
                    lang,
                    "users_stats_row",
                    idx=idx,
                    label=label,
                    total=total,
                    audio=audio,
                    video=video,
                )
            )
    else:
        lines.append(t(lang, "users_stats_empty"))

    rows: list[list[InlineKeyboardButton]] = []
    if total_pages > 1:
        nav: list[InlineKeyboardButton] = []
        if page > 0:
            nav.append(InlineKeyboardButton(text="⬅️", callback_data=f"usr:stats:{page - 1}"))
        nav.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="mdl:noop"))
        if page + 1 < total_pages:
            nav.append(InlineKeyboardButton(text="➡️", callback_data=f"usr:stats:{page + 1}"))
        rows.append(nav)

    rows.append(
        [
            InlineKeyboardButton(text=t(lang, "users_stats_refresh_btn"), callback_data=f"usr:stats:{page}"),
            InlineKeyboardButton(text=t(lang, "users_stats_back_btn"), callback_data="usr:list:0"),
        ]
    )
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


def build_vocab_menu(
    terms: list[str],
    page: int = 0,
    ui_lang: str = "ru",
) -> tuple[str, InlineKeyboardMarkup]:
    del page
    lang = normalize_ui_lang(ui_lang)
    lines = [
        t(lang, "vocab_title", count=len(terms), max_terms=MAX_VOCABULARY_TERMS),
        t(lang, "vocab_desc"),
    ]
    if not terms:
        lines.append(t(lang, "vocab_empty_status"))
    elif len(terms) > 100:
        lines.append(t(lang, "vocab_limit_warn"))

    lines.extend(["", t(lang, "vocab_quick_cmds")])

    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(text=t(lang, "vocab_add_btn"), callback_data="voc:add"),
            InlineKeyboardButton(text=t(lang, "vocab_del_btn"), callback_data="voc:delmode"),
        ]
    ]

    if terms:
        rows.append(
            [
                InlineKeyboardButton(text=t(lang, "vocab_export_btn"), callback_data="voc:export"),
                InlineKeyboardButton(text=t(lang, "vocab_clear_btn"), callback_data="voc:clear"),
            ]
        )

    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


def build_cancel_keyboard(ui_lang: str = "ru") -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text=t(ui_lang, "cancel_btn"), callback_data="adm:cancel")]]
    )


def build_cancel_delete_keyboard(ui_lang: str = "ru") -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=t(ui_lang, "cancel_btn"), callback_data="usr:del_cancel")]
        ]
    )


def build_undo_delete_keyboard(undo_id: str, ui_lang: str = "ru") -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=t(ui_lang, "users_undo_btn"),
                    callback_data=f"usr:undo:msg:{undo_id}",
                )
            ]
        ]
    )


def build_mode_menu(prefs: UserPrefs) -> tuple[str, InlineKeyboardMarkup]:
    lang = normalize_ui_lang(prefs.ui_lang)
    current_engine = engine_label(lang, prefs.engine)
    text = t(lang, "model_menu_text", engine=current_engine, flash_model=prefs.flash_model)

    rows: list[list[InlineKeyboardButton]] = []
    for code, title in ENGINE_LABELS_BY_LANG[lang].items():
        mark = "✅ " if prefs.engine == code else ""
        rows.append([InlineKeyboardButton(text=f"{mark}{title}", callback_data=f"eng:{code}")])

    rows.append(
        [
            InlineKeyboardButton(
                text=t(lang, "model_pick_flash_btn"),
                callback_data="mdl:list:0",
            )
        ]
    )
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


async def build_flash_models_menu(
    gemini: GeminiHybridClient,
    prefs: UserPrefs,
    page: int = 0,
    force_refresh: bool = False,
) -> tuple[str, InlineKeyboardMarkup]:
    lang = normalize_ui_lang(prefs.ui_lang)
    models, warn = await gemini.registry.list_models(force_refresh=force_refresh)
    total_pages = max(1, (len(models) + MODELS_PER_PAGE - 1) // MODELS_PER_PAGE)
    page = max(0, min(page, total_pages - 1))

    rows: list[list[InlineKeyboardButton]] = []
    if page == 0:
        for code, key in (
            ("auto_lite", "model_auto_lite_btn"),
            ("auto", "model_auto_btn"),
        ):
            mark = "✅ " if prefs.flash_model == code else ""
            rows.append(
                [InlineKeyboardButton(text=f"{mark}{t(lang, key)}", callback_data=f"mdl:set:{code}")]
            )

    start = page * MODELS_PER_PAGE
    for idx, info in enumerate(models[start : start + MODELS_PER_PAGE], start=start):
        mark = "✅ " if prefs.flash_model == info.model_id else ""
        rows.append(
            [InlineKeyboardButton(text=f"{mark}{info.model_id}", callback_data=f"mdl:pick:{idx}")]
        )

    nav: list[InlineKeyboardButton] = []
    if page > 0:
        nav.append(InlineKeyboardButton(text="⬅️", callback_data=f"mdl:list:{page - 1}"))
    nav.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="mdl:noop"))
    if page + 1 < total_pages:
        nav.append(InlineKeyboardButton(text="➡️", callback_data=f"mdl:list:{page + 1}"))
    rows.append(nav)

    rows.append(
        [
            InlineKeyboardButton(text=t(lang, "model_refresh_btn"), callback_data="mdl:refresh"),
            InlineKeyboardButton(text=t(lang, "model_modes_btn"), callback_data="mdl:root"),
        ]
    )

    lines = [
        t(lang, "model_flash_title"),
        t(lang, "model_flash_current", flash_model=prefs.flash_model),
    ]
    if warn:
        lines.append(f"⚠️ {warn}")

    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


def _format_char_count(count: int) -> str:
    return f"{count:,}".replace(",", "\u00a0")


def build_result_actions(
    job_id: str,
    used_engine: str,
    ui_lang: str = "ru",
    translate_target_lang: str | None = None,
) -> InlineKeyboardMarkup:
    lang = normalize_ui_lang(ui_lang)
    rows: list[list[InlineKeyboardButton]] = []

    if used_engine == "youtube_txt_only":
        rows.append(
            [
                InlineKeyboardButton(
                    text=t(lang, "act_yt_txt_btn"),
                    callback_data=f"act:{job_id}:txt",
                )
            ]
        )
    elif used_engine in ("youtube_subtitles", "youtube_direct"):
        row1 = [
            InlineKeyboardButton(
                text=t(lang, "act_summary_btn"),
                callback_data=f"act:{job_id}:summary",
            )
        ]
        if used_engine == "youtube_subtitles":
            row1.append(
                InlineKeyboardButton(
                    text=t(lang, "act_yt_direct_btn"),
                    callback_data=f"act:{job_id}:yt_direct",
                )
            )
        row2 = [
            InlineKeyboardButton(
                text=t(lang, "act_yt_txt_btn"),
                callback_data=f"act:{job_id}:txt",
            )
        ]
        rows.extend([row1, row2])
    else:
        row1 = []
        if used_engine.startswith("transcribe"):
            row1.append(
                InlineKeyboardButton(
                    text=t(lang, "act_flash_btn"),
                    callback_data=f"act:{job_id}:flash",
                )
            )
        else:
            row1.append(
                InlineKeyboardButton(
                    text=t(lang, "act_smart_btn"),
                    callback_data=f"act:{job_id}:smart",
                )
            )

        if used_engine != "transcribe_diarize":
            row1.append(
                InlineKeyboardButton(
                    text=t(lang, "act_diarize_btn"),
                    callback_data=f"act:{job_id}:diarize",
                )
            )

        row2 = [
            InlineKeyboardButton(
                text=t(lang, "act_summary_btn"),
                callback_data=f"act:{job_id}:summary",
            )
        ]
        rows.extend([row1, row2])

    if translate_target_lang:
        norm_target = normalize_translate_lang(translate_target_lang)
        rows.append(
            [
                InlineKeyboardButton(
                    text=translate_button_label(norm_target),
                    callback_data=f"act:{job_id}:tr:{norm_target}",
                )
            ]
        )

    return InlineKeyboardMarkup(inline_keyboard=rows)


async def resolve_translation_target(
    text: str,
    prefs: UserPrefs,
    gemini: GeminiHybridClient | None,
) -> str | None:
    """
    Проверяет язык получившейся расшифровки.
    Возвращает код целевого языка перевода, если текст на другом языке, иначе None.
    """
    target_lang = normalize_translate_lang(prefs.translate_lang)
    detected, is_confident = detect_language_heuristic(text)

    if gemini is not None and needs_llm_language_check(text, target_lang, detected, is_confident):
        llm_detected = await gemini.detect_text_language(text, prefs.flash_model)
        if llm_detected:
            detected = llm_detected

    if detected is None:
        return None
    if detected == target_lang:
        return None
    return target_lang


async def send_chunked_result(
    message: Message,
    result: TranscriptionResult,
    reply_markup: InlineKeyboardMarkup | None = None,
    ui_lang: str = "ru",
) -> None:
    max_chunk = 4000
    text = result.text.strip()
    chunks = [text[i : i + max_chunk] for i in range(0, len(text), max_chunk)] or [
        t(ui_lang, "empty_response")
    ]

    for idx, chunk in enumerate(chunks):
        is_last = idx == len(chunks) - 1
        await message.reply(
            chunk,
            reply_markup=reply_markup if is_last else None,
            disable_notification=True,
            parse_mode=None,
        )


async def run_engine(
    gemini: GeminiHybridClient,
    engine: str,
    flash_model: str,
    media_bytes: bytes,
    mime_type: str,
    is_video_note: bool,
    on_status: Callable[[str], Awaitable[None]],
    allow_fallback: bool = True,
    ignore_cooldown: bool = False,
    ui_lang: str = "ru",
    tinyasr: TinyAsrClient | None = None,
) -> TranscriptionResult:
    fallback = flash_model if allow_fallback else None
    if engine == "tinyasr_hybrid":
        if tinyasr is not None and tinyasr.is_available():
            raw_asr = None
            try:
                raw_asr = await tinyasr.transcribe(
                    media_bytes=media_bytes,
                    mime_type=mime_type,
                    vocab=gemini.get_vocabulary(),
                    on_status=on_status,
                    ui_lang=ui_lang,
                )
            except Exception as exc:
                logger.warning("TinyASR failed (%s) — falling back to Gemini audio", format_exc_brief(exc))

            usable_local = (
                raw_asr is not None
                and not raw_asr.no_speech
                and bool(raw_asr.text.strip())
                and raw_asr.prob >= tinyasr.min_lang_prob
            )
            if usable_local and raw_asr is not None:
                await on_status(t(ui_lang, "tinyasr_polishing"))
                try:
                    return await gemini.polish_transcript_text(
                        raw_text=raw_asr.text,
                        flash_selection=flash_model,
                        detected_lang=raw_asr.language,
                        on_status=on_status,
                        ui_lang=ui_lang,
                    )
                except Exception as exc:
                    logger.warning(
                        "Flash-Lite proofreading failed (%s) — returning raw TinyASR text",
                        format_exc_brief(exc),
                    )
                    await on_status(t(ui_lang, "tinyasr_llm_fallback_raw"))
                    return TranscriptionResult(
                        text=raw_asr.text.strip(),
                        model_label=f"tinyasr ({raw_asr.language})",
                        fallback_used=True,
                        key_used="local",
                    )

            logger.info(
                "TinyASR result not usable (res=%s) — switching to Gemini audio",
                (
                    f"lang={raw_asr.language},prob={raw_asr.prob:.2f},no_speech={raw_asr.no_speech},len={len(raw_asr.text)}"
                    if raw_asr is not None
                    else "error"
                ),
            )
            await on_status(t(ui_lang, "tinyasr_fallback_cloud"))
            try:
                return await gemini.transcribe_dedicated(
                    media_bytes,
                    mime_type,
                    is_video_note,
                    mode="smart",
                    on_status=on_status,
                    fallback_flash_selection=fallback,
                    ignore_cooldown=ignore_cooldown,
                    ui_lang=ui_lang,
                )
            except Exception:
                if raw_asr is not None and raw_asr.text.strip():
                    logger.warning("Gemini audio fallback also failed — returning low-confidence TinyASR text")
                    return TranscriptionResult(
                        text=raw_asr.text.strip(),
                        model_label=f"tinyasr ({raw_asr.language})",
                        fallback_used=True,
                        key_used="local",
                    )
                raise

        return await gemini.transcribe_dedicated(
            media_bytes,
            mime_type,
            is_video_note,
            mode="smart",
            on_status=on_status,
            fallback_flash_selection=fallback,
            ignore_cooldown=ignore_cooldown,
            ui_lang=ui_lang,
        )
    if engine == "flash_summary":
        return await gemini.transcribe_flash_lite(
            media_bytes,
            mime_type,
            flash_model,
            with_summary=True,
            on_status=on_status,
            ui_lang=ui_lang,
        )
    if engine == "transcribe_smart":
        return await gemini.transcribe_dedicated(
            media_bytes,
            mime_type,
            is_video_note,
            mode="smart",
            on_status=on_status,
            fallback_flash_selection=fallback,
            ignore_cooldown=ignore_cooldown,
            ui_lang=ui_lang,
        )
    if engine == "transcribe_verbatim":
        return await gemini.transcribe_dedicated(
            media_bytes,
            mime_type,
            is_video_note,
            mode="verbatim",
            on_status=on_status,
            fallback_flash_selection=fallback,
            ignore_cooldown=ignore_cooldown,
            ui_lang=ui_lang,
        )
    if engine == "transcribe_diarize":
        return await gemini.transcribe_dedicated(
            media_bytes,
            mime_type,
            is_video_note,
            mode="diarize",
            on_status=on_status,
            fallback_flash_selection=fallback,
            ignore_cooldown=ignore_cooldown,
            ui_lang=ui_lang,
        )
    return await gemini.transcribe_flash_lite(
        media_bytes,
        mime_type,
        flash_model,
        with_summary=False,
        on_status=on_status,
        ui_lang=ui_lang,
    )


def create_router(
    config: Config,
    storage: Storage,
    gemini: GeminiHybridClient,
    mtproto: MtprotoMediaDownloader | None = None,
    app_version: AppVersion | None = None,
    tinyasr: TinyAsrClient | None = None,
) -> Router:
    router = Router()
    pending_admin_input: dict[int, str] = {}

    def _prefs(user_id: int) -> UserPrefs:
        return storage.get_user_prefs(user_id, config.default_engine, config.gemini_models)

    def _lang(user_id: int) -> str:
        return normalize_ui_lang(_prefs(user_id).ui_lang)

    def _is_admin(user_id: int) -> bool:
        return user_id in config.admin_ids

    async def _sync_user_commands(bot: Bot, user_id: int, ui_lang: str) -> None:
        try:
            await bot.set_my_commands(
                build_bot_commands(ui_lang=ui_lang, is_admin=_is_admin(user_id)),
                scope=BotCommandScopeChat(chat_id=user_id),
            )
        except Exception as exc:
            logger.debug("Не удалось обновить меню команд для %s: %s", user_id, exc)

    async def _apply_add_user(message: Message, raw_arg: str) -> None:
        if not message.from_user:
            return
        lang = _lang(message.from_user.id)
        try:
            target_id, note = parse_user_add_input(raw_arg)
        except ValueError as exc:
            await message.answer(f"⚠️ {exc}", parse_mode=None)
            return

        if target_id in config.admin_ids:
            await message.answer(t(lang, "users_already_admin", user_id=target_id), parse_mode=None)
            return
        if target_id in config.user_ids:
            await message.answer(t(lang, "users_already_env", user_id=target_id), parse_mode=None)
            return

        created = storage.add_dynamic_user(
            user_id=target_id,
            note=note,
            added_by=message.from_user.id,
        )
        dynamic_users = storage.list_dynamic_users()
        user_num = next(
            (idx for idx, item in enumerate(dynamic_users, start=1) if item.user_id == target_id),
            len(dynamic_users),
        )
        saved_item = next((item for item in dynamic_users if item.user_id == target_id), None)
        saved_name = (saved_item.note if saved_item else note) or t(lang, "not_specified")

        key = "users_added_ok" if created else "users_already_in_list"
        await message.answer(
            t(lang, key, num=user_num, user_id=target_id, name=saved_name),
            parse_mode=None,
        )

    async def _apply_del_user(message: Message, raw_arg: str) -> None:
        if not message.from_user:
            return
        lang = _lang(message.from_user.id)
        raw_clean = raw_arg.strip()
        if raw_clean.startswith(("№", "#")):
            await _apply_del_user_by_index(message, raw_clean, interactive=False)
            return
        raw_id = raw_clean.split()[0] if raw_clean else ""
        if not raw_id.isdigit():
            await message.answer(t(lang, "users_del_id_hint"), parse_mode=None)
            return
        target_id = int(raw_id)
        if target_id in config.allowed_ids:
            await message.answer(
                t(lang, "users_del_env_blocked", user_id=target_id),
                parse_mode=None,
            )
            return
        undo = storage.remove_dynamic_user_with_undo(target_id)
        if undo is not None:
            name_display = undo.note or t(lang, "not_specified")
            await message.answer(
                t(lang, "users_del_by_id_ok", user_id=target_id, name=name_display),
                reply_markup=build_undo_delete_keyboard(undo.undo_id, ui_lang=lang),
                parse_mode=None,
            )
        else:
            await message.answer(t(lang, "users_del_not_found", user_id=target_id), parse_mode=None)

    async def _apply_del_user_by_index(
        message: Message,
        raw_arg: str,
        interactive: bool = True,
    ) -> bool:
        if not message.from_user:
            return True
        lang = _lang(message.from_user.id)
        dynamic_users = storage.list_dynamic_users()
        if not dynamic_users:
            await message.answer(t(lang, "users_del_list_empty"), parse_mode=None)
            return True

        try:
            idx = parse_user_index_input(raw_arg)
        except ValueError as exc:
            await message.answer(
                f"⚠️ {exc}",
                reply_markup=build_cancel_delete_keyboard(lang) if interactive else None,
                parse_mode=None,
            )
            return False

        if idx > len(dynamic_users):
            await message.answer(
                t(lang, "users_del_idx_not_found", idx=idx, count=len(dynamic_users)),
                reply_markup=build_cancel_delete_keyboard(lang) if interactive else None,
                parse_mode=None,
            )
            return False

        target = dynamic_users[idx - 1]
        undo = storage.remove_dynamic_user_with_undo(target.user_id)
        name_display = target.note or t(lang, "not_specified")
        undo_kb = build_undo_delete_keyboard(undo.undo_id, ui_lang=lang) if undo else None
        await message.answer(
            t(lang, "users_del_by_idx_ok", idx=idx, user_id=target.user_id, name=name_display),
            reply_markup=undo_kb,
            parse_mode=None,
        )
        return True

    async def _apply_vocab_add(message: Message, raw_arg: str) -> None:
        if not message.from_user:
            return
        lang = _lang(message.from_user.id)
        terms = parse_vocab_terms(raw_arg)
        if not terms:
            await message.answer(t(lang, "vocab_add_empty"), parse_mode=None)
            return
        added, existed, skipped = storage.add_vocabulary_terms(terms)
        parts: list[str] = []
        if added:
            parts.append(t(lang, "vocab_added", count=len(added), items=", ".join(added)))
        if existed:
            parts.append(t(lang, "vocab_existed", count=len(existed), items=", ".join(existed)))
        if skipped:
            parts.append(
                t(
                    lang,
                    "vocab_skipped",
                    max_terms=MAX_VOCABULARY_TERMS,
                    count=len(skipped),
                    items=", ".join(skipped),
                )
            )
        parts.append(t(lang, "vocab_total", count=len(storage.list_vocabulary())))
        await message.answer("\n".join(parts), parse_mode=None)

    async def _apply_vocab_del(message: Message, raw_arg: str) -> None:
        if not message.from_user:
            return
        lang = _lang(message.from_user.id)
        terms = parse_vocab_terms(raw_arg)
        if not terms:
            await message.answer(t(lang, "vocab_del_empty"), parse_mode=None)
            return
        removed, not_found = storage.remove_vocabulary_terms(terms)
        parts: list[str] = []
        if removed:
            parts.append(t(lang, "vocab_removed", count=len(removed), items=", ".join(removed)))
        if not_found:
            parts.append(
                t(lang, "vocab_not_found", count=len(not_found), items=", ".join(not_found))
            )
        parts.append(t(lang, "vocab_remaining", count=len(storage.list_vocabulary())))
        await message.answer("\n".join(parts), parse_mode=None)

    # --- Базовые команды ---

    @router.message(Command("start"))
    async def cmd_start(message: Message) -> None:
        if not message.from_user:
            return
        pending_admin_input.pop(message.from_user.id, None)
        storage.upsert_user_display_name(
            message.from_user.id,
            _format_user_profile_label(message.from_user),
        )
        prefs = _prefs(message.from_user.id)
        lang = normalize_ui_lang(prefs.ui_lang)
        admin_extra = t(lang, "start_admin_extra") if _is_admin(message.from_user.id) else ""
        await message.answer(
            t(
                lang,
                "start_text",
                engine=engine_label(lang, prefs.engine),
                translate_lang=translate_lang_info(prefs.translate_lang).label,
                admin_extra=admin_extra,
            ),
            reply_markup=build_main_keyboard(lang),
            parse_mode=None,
        )

    @router.message(Command("model"))
    @router.message(F.text.in_(MODEL_BUTTON_TEXTS))
    async def cmd_model(message: Message) -> None:
        if not message.from_user:
            return
        pending_admin_input.pop(message.from_user.id, None)
        prefs = _prefs(message.from_user.id)
        text, kb = build_mode_menu(prefs)
        await message.answer(text, reply_markup=kb, parse_mode=None)

    @router.message(Command("settings"))
    @router.message(F.text.in_(SETTINGS_BUTTON_TEXTS))
    async def cmd_settings(message: Message) -> None:
        if not message.from_user:
            return
        pending_admin_input.pop(message.from_user.id, None)
        prefs = _prefs(message.from_user.id)
        text, kb = build_settings_menu(prefs)
        await message.answer(text, reply_markup=kb, parse_mode=None)

    @router.message(Command("manual"))
    @router.message(F.text.in_(MANUAL_BUTTON_TEXTS))
    async def cmd_manual(message: Message) -> None:
        if not message.from_user:
            return
        pending_admin_input.pop(message.from_user.id, None)
        lang = _lang(message.from_user.id)
        await message.answer(build_manual_text(lang), parse_mode=None)

    @router.message(Command("about"))
    @router.message(F.text.in_(ABOUT_BUTTON_TEXTS))
    async def cmd_about(message: Message) -> None:
        if not message.from_user:
            return
        pending_admin_input.pop(message.from_user.id, None)
        lang = _lang(message.from_user.id)
        await message.answer(
            build_about_text(lang, app_version=app_version),
            parse_mode=ParseMode.HTML,
            link_preview_options=LinkPreviewOptions(is_disabled=True),
        )

    @router.message(Command("status"))
    @router.message(F.text.in_(STATUS_BUTTON_TEXTS))
    async def cmd_status(message: Message) -> None:
        if not message.from_user:
            return
        pending_admin_input.pop(message.from_user.id, None)
        storage.upsert_user_display_name(
            message.from_user.id,
            _format_user_profile_label(message.from_user),
        )
        is_admin = _is_admin(message.from_user.id)
        prefs = _prefs(message.from_user.id)
        if is_admin:
            chain = (
                await gemini.registry.resolve_polish_chain(prefs.flash_model)
                if prefs.engine == "tinyasr_hybrid"
                else await gemini.registry.resolve_flash_chain(prefs.flash_model)
            )
        else:
            chain = []
        stats = storage.get_transcription_stats()
        cooldowns = gemini.registry.active_cooldowns() if is_admin else {}
        vocab_count = len(storage.list_vocabulary()) if is_admin else 0
        dynamic_users = storage.list_dynamic_users()
        dyn_count = len(dynamic_users)
        total_users_count = len(config.allowed_ids | {u.user_id for u in dynamic_users})
        lang_ui = normalize_ui_lang(prefs.ui_lang)
        if tinyasr is not None and tinyasr.is_available():
            tinyasr_status = t(lang_ui, "status_tinyasr_ready", langs=tinyasr.supported_languages_count())
        else:
            tinyasr_status = t(lang_ui, "status_tinyasr_off")
        text = build_status_text(
            prefs=prefs,
            chain=chain,
            stats=stats,
            config=config,
            cooldowns=cooldowns,
            is_admin=is_admin,
            vocab_count=vocab_count,
            dynamic_users_count=dyn_count,
            total_users_count=total_users_count,
            tinyasr_status=tinyasr_status,
        )
        await message.answer(text, parse_mode=None)

    # --- Callback-обработчики /settings ---

    @router.callback_query(F.data == "set:root")
    async def cb_settings_root(callback: CallbackQuery) -> None:
        if not callback.message:
            return
        prefs = _prefs(callback.from_user.id)
        text, kb = build_settings_menu(prefs)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer()

    @router.callback_query(F.data == "set:ui_menu")
    async def cb_settings_ui_menu(callback: CallbackQuery) -> None:
        if not callback.message:
            return
        prefs = _prefs(callback.from_user.id)
        text, kb = build_ui_lang_menu(prefs)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer()

    @router.callback_query(F.data == "set:tr_menu")
    async def cb_settings_tr_menu(callback: CallbackQuery) -> None:
        if not callback.message:
            return
        prefs = _prefs(callback.from_user.id)
        text, kb = build_translate_lang_menu(prefs)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer()

    @router.callback_query(F.data.startswith("set:ui:"))
    async def cb_settings_set_ui(callback: CallbackQuery, bot: Bot) -> None:
        if not callback.data or not callback.message:
            return
        code = normalize_ui_lang(callback.data.split(":", 2)[2])
        new_prefs = storage.save_user_languages(
            user_id=callback.from_user.id,
            default_engine=config.default_engine,
            default_flash_model=config.gemini_models,
            ui_lang=code,
        )
        await _sync_user_commands(bot, callback.from_user.id, code)
        text, kb = build_settings_menu(new_prefs)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        lbl = ui_lang_label(code)
        await callback.message.answer(
            t(code, "settings_ui_updated_msg", ui_lang=lbl),
            reply_markup=build_main_keyboard(code),
            parse_mode=None,
        )
        await callback.answer(t(code, "settings_ui_updated_toast", ui_lang=lbl))

    @router.callback_query(F.data.startswith("set:tr:"))
    async def cb_settings_set_tr(callback: CallbackQuery) -> None:
        if not callback.data or not callback.message:
            return
        tr_code = normalize_translate_lang(callback.data.split(":", 2)[2])
        new_prefs = storage.save_user_languages(
            user_id=callback.from_user.id,
            default_engine=config.default_engine,
            default_flash_model=config.gemini_models,
            translate_lang=tr_code,
        )
        lang = normalize_ui_lang(new_prefs.ui_lang)
        text, kb = build_settings_menu(new_prefs)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer(
            t(lang, "settings_tr_updated_toast", translate_lang=translate_lang_info(tr_code).label)
        )

    # --- Админ-команды: /users, /adduser, /deluser ---

    @router.message(Command("users"))
    async def cmd_users(message: Message) -> None:
        if not message.from_user:
            return
        pending_admin_input.pop(message.from_user.id, None)
        lang = _lang(message.from_user.id)
        if not _is_admin(message.from_user.id):
            await message.answer(t(lang, "admin_only"), parse_mode=None)
            return

        raw = (message.text or "").strip()
        parts = raw.split(maxsplit=2)
        if len(parts) >= 2:
            sub = parts[1].lower()
            arg = parts[2] if len(parts) > 2 else ""
            if sub in ("add", "+"):
                await _apply_add_user(message, arg)
                return
            if sub in ("del", "delete", "rm", "remove", "-"):
                await _apply_del_user(message, arg)
                return
            if sub in ("stats", "stat"):
                text, kb = build_users_stats_menu(
                    config,
                    storage.list_dynamic_users(),
                    storage.list_user_transcription_stats(),
                    page=0,
                    ui_lang=lang,
                )
                await message.answer(text, reply_markup=kb, parse_mode=None)
                return
            if sub.isdigit():
                rest = f"{sub} {arg}".strip()
                await _apply_add_user(message, rest)
                return

        text, kb = build_users_menu(
            config,
            storage.list_dynamic_users(),
            page=0,
            last_undo=storage.get_latest_deleted_user_undo(),
            ui_lang=lang,
        )
        await message.answer(text, reply_markup=kb, parse_mode=None)

    @router.message(Command("adduser"))
    async def cmd_adduser(message: Message) -> None:
        if not message.from_user:
            return
        pending_admin_input.pop(message.from_user.id, None)
        lang = _lang(message.from_user.id)
        if not _is_admin(message.from_user.id):
            await message.answer(t(lang, "admin_only"), parse_mode=None)
            return
        parts = (message.text or "").strip().split(maxsplit=1)
        arg = parts[1] if len(parts) > 1 else ""
        if not arg:
            pending_admin_input[message.from_user.id] = "add_user"
            await message.answer(
                t(lang, "users_add_prompt"),
                reply_markup=build_cancel_keyboard(lang),
                parse_mode=None,
            )
            return
        await _apply_add_user(message, arg)

    @router.message(Command("deluser"))
    async def cmd_deluser(message: Message) -> None:
        if not message.from_user:
            return
        pending_admin_input.pop(message.from_user.id, None)
        lang = _lang(message.from_user.id)
        if not _is_admin(message.from_user.id):
            await message.answer(t(lang, "admin_only"), parse_mode=None)
            return
        parts = (message.text or "").strip().split(maxsplit=1)
        arg = parts[1] if len(parts) > 1 else ""
        await _apply_del_user(message, arg)

    # --- Админ-команда: /vocab ---

    @router.message(Command("vocab"))
    async def cmd_vocab(message: Message) -> None:
        if not message.from_user:
            return
        pending_admin_input.pop(message.from_user.id, None)
        lang = _lang(message.from_user.id)
        if not _is_admin(message.from_user.id):
            await message.answer(t(lang, "admin_only"), parse_mode=None)
            return

        raw = (message.text or "").strip()
        parts = raw.split(maxsplit=2)
        if len(parts) >= 2:
            sub = parts[1].lower()
            arg = parts[2] if len(parts) > 2 else ""
            if sub in ("add", "+"):
                await _apply_vocab_add(message, arg)
                return
            if sub in ("del", "delete", "rm", "remove", "-"):
                await _apply_vocab_del(message, arg)
                return
            if sub == "export":
                terms = storage.list_vocabulary()
                if not terms:
                    await message.answer(t(lang, "vocab_export_empty"), parse_mode=None)
                    return
                payload = ("\n".join(terms) + "\n").encode("utf-8")
                doc = BufferedInputFile(payload, filename="vocabulary.txt")
                await message.answer_document(
                    doc,
                    caption=t(lang, "vocab_export_caption", count=len(terms)),
                )
                return
            if sub == "clear":
                count = storage.clear_vocabulary()
                await message.answer(t(lang, "vocab_cleared", count=count), parse_mode=None)
                return

        text, kb = build_vocab_menu(storage.list_vocabulary(), ui_lang=lang)
        await message.answer(text, reply_markup=kb, parse_mode=None)

    # --- Callback-обработчики админ-меню ---

    @router.callback_query(F.data.startswith("req:approve:"))
    async def cb_access_request_approve(callback: CallbackQuery, bot: Bot) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        if not callback.data:
            return
        uid_str = callback.data.split(":", 2)[2]
        if not uid_str.isdigit():
            await callback.answer(t(lang, "invalid_id"), show_alert=True)
            return
        target_id = int(uid_str)

        already_allowed = target_id in config.allowed_ids or storage.is_dynamic_user(target_id)
        req = storage.get_access_request(target_id)
        note = req.format_note() if req else ""

        if already_allowed:
            storage.set_access_request_status(target_id, "approved")
            if callback.message:
                try:
                    await callback.message.edit_text(
                        t(lang, "req_already_allowed", user_id=target_id),
                        parse_mode=None,
                    )
                except TelegramBadRequest:
                    pass
            await callback.answer(t(lang, "req_already_allowed_toast"))
            return

        storage.add_dynamic_user(
            user_id=target_id,
            note=note,
            added_by=callback.from_user.id,
        )
        storage.set_access_request_status(target_id, "approved")

        dynamic_users = storage.list_dynamic_users()
        user_num = next(
            (idx for idx, item in enumerate(dynamic_users, start=1) if item.user_id == target_id),
            len(dynamic_users),
        )
        name_display = note or t(lang, "not_specified")
        if callback.message:
            try:
                await callback.message.edit_text(
                    t(lang, "req_approved_card", num=user_num, user_id=target_id, name=name_display),
                    parse_mode=None,
                )
            except TelegramBadRequest:
                pass

        target_lang = _lang(target_id)
        try:
            await bot.send_message(
                chat_id=target_id,
                text=t(target_lang, "req_approved_welcome"),
                reply_markup=build_main_keyboard(target_lang),
                disable_notification=True,
                parse_mode=None,
            )
        except Exception as exc:
            logger.warning(
                "Не удалось уведомить пользователя %s об одобрении доступа: %s",
                target_id,
                format_exc_brief(exc),
            )

        logger.info(
            "Админ %s одобрил доступ пользователю id=%s",
            callback.from_user.id,
            target_id,
        )
        await callback.answer(t(lang, "req_approved_toast", user_id=target_id))

    @router.callback_query(F.data.startswith("req:deny:"))
    async def cb_access_request_deny(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        if not callback.data:
            return
        uid_str = callback.data.split(":", 2)[2]
        if not uid_str.isdigit():
            await callback.answer(t(lang, "invalid_id"), show_alert=True)
            return
        target_id = int(uid_str)

        if target_id in config.allowed_ids or storage.is_dynamic_user(target_id):
            if callback.message:
                try:
                    await callback.message.edit_text(
                        t(lang, "req_already_allowed_manage", user_id=target_id),
                        parse_mode=None,
                    )
                except TelegramBadRequest:
                    pass
            await callback.answer(t(lang, "req_already_allowed_toast"))
            return

        req = storage.get_access_request(target_id)
        note = req.format_note() if req else ""
        storage.set_access_request_status(target_id, "denied")
        user_line = t(lang, "req_denied_user_line", note=note) if note else ""
        if callback.message:
            try:
                await callback.message.edit_text(
                    t(lang, "req_denied_card", user_id=target_id, user_line=user_line),
                    parse_mode=None,
                )
            except TelegramBadRequest:
                pass
        logger.info(
            "Админ %s отклонил запрос доступа пользователя id=%s",
            callback.from_user.id,
            target_id,
        )
        await callback.answer(t(lang, "req_denied_toast"))

    @router.callback_query(F.data == "adm:cancel")
    async def cb_admin_cancel(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        pending_admin_input.pop(callback.from_user.id, None)
        if callback.message:
            try:
                await callback.message.edit_text(t(lang, "action_cancelled"), parse_mode=None)
            except TelegramBadRequest:
                pass
        await callback.answer(t(lang, "cancelled_toast"))

    @router.callback_query(F.data == "usr:add")
    async def cb_users_add(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        pending_admin_input[callback.from_user.id] = "add_user"
        if callback.message:
            await callback.message.answer(
                t(lang, "users_add_prompt"),
                reply_markup=build_cancel_keyboard(lang),
                parse_mode=None,
            )
        await callback.answer()

    @router.callback_query(F.data.startswith("usr:list:"))
    async def cb_users_list(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        if not callback.data or not callback.message:
            return
        page = int(callback.data.split(":")[2])
        text, kb = build_users_menu(
            config,
            storage.list_dynamic_users(),
            page=page,
            last_undo=storage.get_latest_deleted_user_undo(),
            ui_lang=lang,
        )
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer()

    @router.callback_query(F.data.startswith("usr:stats:"))
    async def cb_users_stats(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        if not callback.data or not callback.message:
            return
        page = int(callback.data.split(":")[2])
        text, kb = build_users_stats_menu(
            config,
            storage.list_dynamic_users(),
            storage.list_user_transcription_stats(),
            page=page,
            ui_lang=lang,
        )
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer()

    @router.callback_query(F.data == "usr:delmode")
    async def cb_users_delmode(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        dynamic_users = storage.list_dynamic_users()
        if not dynamic_users:
            await callback.answer(t(lang, "users_del_list_empty_toast"), show_alert=True)
            return
        pending_admin_input[callback.from_user.id] = "del_user_index"
        if callback.message:
            await callback.message.answer(
                t(lang, "users_del_prompt", count=len(dynamic_users)),
                reply_markup=build_cancel_delete_keyboard(lang),
                parse_mode=None,
            )
        await callback.answer()

    @router.callback_query(F.data == "usr:del_cancel")
    async def cb_users_del_cancel(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        pending_admin_input.pop(callback.from_user.id, None)
        if callback.message:
            try:
                await callback.message.edit_text(t(lang, "action_cancelled"), parse_mode=None)
            except TelegramBadRequest:
                pass
        await callback.answer(t(lang, "cancelled_toast"))

    @router.callback_query(F.data.startswith("usr:undo:"))
    async def cb_users_undo(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        if not callback.data:
            return
        parts = callback.data.split(":", 3)
        if len(parts) == 4:
            _, _, source, undo_id = parts
        elif len(parts) == 3:
            _, _, undo_id = parts
            source = "msg"
        else:
            await callback.answer(t(lang, "invalid_data"), show_alert=True)
            return

        restored = storage.restore_deleted_user(undo_id)
        if restored is None:
            if callback.message:
                try:
                    if source == "menu":
                        text, kb = build_users_menu(
                            config,
                            storage.list_dynamic_users(),
                            page=0,
                            last_undo=storage.get_latest_deleted_user_undo(),
                            ui_lang=lang,
                        )
                        await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
                    else:
                        await callback.message.edit_reply_markup(reply_markup=None)
                except TelegramBadRequest:
                    pass
            await callback.answer(t(lang, "users_undo_expired"), show_alert=True)
            return

        dynamic_users = storage.list_dynamic_users()
        user_num = next(
            (idx for idx, item in enumerate(dynamic_users, start=1) if item.user_id == restored.user_id),
            len(dynamic_users),
        )
        name_display = restored.note or t(lang, "not_specified")
        restored_text = t(
            lang,
            "users_undo_restored",
            num=user_num,
            user_id=restored.user_id,
            name=name_display,
        )

        if callback.message:
            if source == "menu":
                text, kb = build_users_menu(
                    config,
                    dynamic_users,
                    page=0,
                    last_undo=storage.get_latest_deleted_user_undo(),
                    ui_lang=lang,
                )
                try:
                    await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
                except TelegramBadRequest:
                    pass
                await callback.message.answer(restored_text, parse_mode=None)
            else:
                try:
                    await callback.message.edit_text(restored_text, parse_mode=None)
                except TelegramBadRequest:
                    pass
                text, kb = build_users_menu(
                    config,
                    dynamic_users,
                    page=0,
                    last_undo=storage.get_latest_deleted_user_undo(),
                    ui_lang=lang,
                )
                await callback.message.answer(text, reply_markup=kb, parse_mode=None)

        logger.info(
            "Админ %s отменил удаление пользователя id=%s",
            callback.from_user.id,
            restored.user_id,
        )
        await callback.answer(t(lang, "users_undo_toast", user_id=restored.user_id))

    @router.callback_query(F.data.startswith("usr:del:"))
    async def cb_users_del_legacy(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        await callback.answer(t(lang, "users_menu_outdated"), show_alert=True)

    @router.callback_query(F.data == "voc:add")
    async def cb_vocab_add(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        pending_admin_input[callback.from_user.id] = "add_vocab"
        if callback.message:
            await callback.message.answer(
                t(lang, "vocab_add_prompt"),
                reply_markup=build_cancel_keyboard(lang),
                parse_mode=None,
            )
        await callback.answer()

    @router.callback_query(F.data == "voc:delmode")
    async def cb_vocab_delmode(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        pending_admin_input[callback.from_user.id] = "del_vocab"
        if callback.message:
            await callback.message.answer(
                t(lang, "vocab_del_prompt"),
                reply_markup=build_cancel_keyboard(lang),
                parse_mode=None,
            )
        await callback.answer()

    @router.callback_query(F.data == "voc:export")
    async def cb_vocab_export(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        terms = storage.list_vocabulary()
        if not terms:
            await callback.answer(t(lang, "vocab_export_empty_toast"), show_alert=True)
            return
        if callback.message:
            payload = ("\n".join(terms) + "\n").encode("utf-8")
            doc = BufferedInputFile(payload, filename="vocabulary.txt")
            await callback.message.answer_document(
                doc,
                caption=t(lang, "vocab_export_caption", count=len(terms)),
            )
        await callback.answer(t(lang, "vocab_export_sent_toast"))

    @router.callback_query(F.data.startswith("voc:list:"))
    async def cb_vocab_list(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        if not callback.message:
            return
        text, kb = build_vocab_menu(storage.list_vocabulary(), ui_lang=lang)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer()

    @router.callback_query(F.data == "voc:clear")
    async def cb_vocab_clear_ask(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        if not callback.message:
            return
        kb = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text=t(lang, "vocab_clear_confirm_btn"),
                        callback_data="voc:clear_ok",
                    ),
                    InlineKeyboardButton(
                        text=t(lang, "cancel_btn"),
                        callback_data="voc:list:0",
                    ),
                ]
            ]
        )
        try:
            await callback.message.edit_text(
                t(lang, "vocab_clear_ask"),
                reply_markup=kb,
                parse_mode=None,
            )
        except TelegramBadRequest:
            pass
        await callback.answer()

    @router.callback_query(F.data == "voc:clear_ok")
    async def cb_vocab_clear_confirm(callback: CallbackQuery) -> None:
        lang = _lang(callback.from_user.id)
        if not _is_admin(callback.from_user.id):
            await callback.answer(t(lang, "admin_only_alert"), show_alert=True)
            return
        if not callback.message:
            return
        count = storage.clear_vocabulary()
        text, kb = build_vocab_menu(storage.list_vocabulary(), ui_lang=lang)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer(t(lang, "vocab_clear_toast", count=count))

    # --- Callback-обработчики выбора режимов и моделей ---

    @router.callback_query(F.data.startswith("eng:"))
    async def cb_select_engine(callback: CallbackQuery) -> None:
        if not callback.data or not callback.message:
            return
        prefs = _prefs(callback.from_user.id)
        lang = normalize_ui_lang(prefs.ui_lang)
        engine = callback.data.split(":", 1)[1]
        if engine not in ENGINE_LABELS_BY_LANG[lang]:
            await callback.answer(t(lang, "model_unknown_mode"), show_alert=True)
            return
        storage.save_user_prefs(callback.from_user.id, engine, prefs.flash_model)
        new_prefs = _prefs(callback.from_user.id)
        text, kb = build_mode_menu(new_prefs)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer(t(lang, "model_mode_selected", engine=engine_label(lang, engine)))

    @router.callback_query(F.data == "mdl:root")
    async def cb_model_root(callback: CallbackQuery) -> None:
        if not callback.message:
            return
        prefs = _prefs(callback.from_user.id)
        text, kb = build_mode_menu(prefs)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer()

    @router.callback_query(F.data == "mdl:noop")
    async def cb_noop(callback: CallbackQuery) -> None:
        await callback.answer()

    @router.callback_query(F.data.startswith("mdl:list:"))
    async def cb_model_list(callback: CallbackQuery) -> None:
        if not callback.data or not callback.message:
            return
        page = int(callback.data.split(":")[2])
        prefs = _prefs(callback.from_user.id)
        text, kb = await build_flash_models_menu(gemini, prefs, page=page)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer()

    @router.callback_query(F.data == "mdl:refresh")
    async def cb_model_refresh(callback: CallbackQuery) -> None:
        if not callback.message:
            return
        prefs = _prefs(callback.from_user.id)
        lang = normalize_ui_lang(prefs.ui_lang)
        text, kb = await build_flash_models_menu(gemini, prefs, page=0, force_refresh=True)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer(t(lang, "model_list_refreshed"))

    @router.callback_query(F.data.startswith("mdl:set:"))
    async def cb_model_set(callback: CallbackQuery) -> None:
        if not callback.data or not callback.message:
            return
        selected = callback.data.split(":", 2)[2]
        prefs = _prefs(callback.from_user.id)
        lang = normalize_ui_lang(prefs.ui_lang)
        storage.save_user_prefs(callback.from_user.id, prefs.engine, selected)
        text, kb = await build_flash_models_menu(gemini, _prefs(callback.from_user.id), page=0)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer(t(lang, "model_selected_toast", selected=selected))

    @router.callback_query(F.data.startswith("mdl:pick:"))
    async def cb_model_pick(callback: CallbackQuery) -> None:
        if not callback.data or not callback.message:
            return
        prefs = _prefs(callback.from_user.id)
        lang = normalize_ui_lang(prefs.ui_lang)
        idx = int(callback.data.split(":")[2])
        models, _ = await gemini.registry.list_models()
        if idx < 0 or idx >= len(models):
            await callback.answer(t(lang, "model_list_outdated"), show_alert=True)
            return
        selected = models[idx].model_id
        storage.save_user_prefs(callback.from_user.id, prefs.engine, selected)
        page = idx // MODELS_PER_PAGE
        text, kb = await build_flash_models_menu(gemini, _prefs(callback.from_user.id), page=page)
        try:
            await callback.message.edit_text(text, reply_markup=kb, parse_mode=None)
        except TelegramBadRequest:
            pass
        await callback.answer(t(lang, "model_picked_toast", selected=selected))

    # --- Обработка медиа (voice, audio, video_note, video + MTProto >20 МБ) ---

    async def _download_media_for_engine(
        bot: Bot,
        file_id: str,
        mime_type: str,
        is_video: bool,
        file_size: int,
        chat_id: int | None,
        message_id: int | None,
        on_status: Callable[[str], Awaitable[None]],
        ui_lang: str,
        redownload: bool = False,
    ) -> tuple[bytes, str, bool]:
        """
        Скачивает медиа для передачи в движок распознавания.
        Возвращает (media_bytes, effective_mime, effective_is_video):
          - для файлов <=20 МБ качает через стандартный Bot API;
          - для файлов >20 МБ (или при TelegramBadRequest 'file is too big') качает через Telethon MTProto
            на диск и сразу извлекает лёгкое аудио через ffmpeg (effective_is_video=False, чтобы не запускать ffmpeg дважды).
        """
        mtproto_ready = bool(mtproto and mtproto.is_enabled)

        if file_size > MAX_TELEGRAM_DOWNLOAD_BYTES:
            if not mtproto_ready or mtproto is None:
                raise RuntimeError(t(ui_lang, "media_too_large"))
            audio_bytes, audio_mime = await mtproto.download_and_extract_audio(
                file_id=file_id,
                mime_type=mime_type,
                file_size=file_size,
                chat_id=chat_id,
                message_id=message_id,
                on_status=on_status,
                ui_lang=ui_lang,
            )
            return audio_bytes, audio_mime, False

        await on_status(t(ui_lang, "media_redownloading" if redownload else "media_downloading"))
        buf = io.BytesIO()
        try:
            await bot.download(file_id, destination=buf)
            return buf.getvalue(), mime_type, is_video
        except TelegramBadRequest as exc:
            if "file is too big" in str(exc).lower() and mtproto_ready and mtproto is not None:
                logger.info("Bot API вернул 'file is too big' — переключаюсь на Telethon MTProto")
                audio_bytes, audio_mime = await mtproto.download_and_extract_audio(
                    file_id=file_id,
                    mime_type=mime_type,
                    file_size=file_size,
                    chat_id=chat_id,
                    message_id=message_id,
                    on_status=on_status,
                    ui_lang=ui_lang,
                )
                return audio_bytes, audio_mime, False
            raise

    @router.message(F.voice | F.audio | F.video_note | F.video)
    async def handle_media(message: Message, bot: Bot) -> None:
        if not message.from_user:
            return
        prefs = _prefs(message.from_user.id)
        lang = normalize_ui_lang(prefs.ui_lang)

        if message.voice:
            file_id = message.voice.file_id
            file_size = message.voice.file_size or 0
            mime_type = message.voice.mime_type or "audio/ogg"
            is_video = False
            duration = message.voice.duration
        elif message.audio:
            file_id = message.audio.file_id
            file_size = message.audio.file_size or 0
            mime_type = message.audio.mime_type or "audio/mpeg"
            is_video = False
            duration = message.audio.duration
        elif message.video_note:
            file_id = message.video_note.file_id
            file_size = message.video_note.file_size or 0
            mime_type = "video/mp4"
            is_video = True
            duration = message.video_note.duration
        else:
            assert message.video is not None
            file_id = message.video.file_id
            file_size = message.video.file_size or 0
            mime_type = message.video.mime_type or "video/mp4"
            is_video = True
            duration = message.video.duration

        mtproto_ready = bool(mtproto and mtproto.is_enabled)
        if file_size > MAX_TELEGRAM_DOWNLOAD_BYTES:
            if not mtproto_ready or mtproto is None:
                await message.reply(t(lang, "media_too_large"), parse_mode=None)
                return
            if file_size > mtproto.max_download_bytes:
                await message.reply(
                    t(lang, "media_too_large_mtproto", max_mb=config.max_mtproto_download_mb),
                    parse_mode=None,
                )
                return

        tracker = StatusTracker(bot, message.chat.id)
        await tracker.start()

        try:
            media_bytes, effective_mime, effective_is_video = await _download_media_for_engine(
                bot=bot,
                file_id=file_id,
                mime_type=mime_type,
                is_video=is_video,
                file_size=file_size,
                chat_id=message.chat.id,
                message_id=message.message_id,
                on_status=tracker.emit,
                ui_lang=lang,
                redownload=False,
            )

            result = await run_engine(
                gemini=gemini,
                engine=prefs.engine,
                flash_model=prefs.flash_model,
                media_bytes=media_bytes,
                mime_type=effective_mime,
                is_video_note=effective_is_video,
                on_status=tracker.emit,
                ui_lang=lang,
                tinyasr=tinyasr,
            )
            job_id = storage.create_audio_job(
                user_id=message.from_user.id,
                file_id=file_id,
                mime_type=mime_type,
                is_video_note=is_video,
                duration_sec=duration,
                last_text=result.text,
                file_size=file_size,
                chat_id=message.chat.id,
                message_id=message.message_id,
            )
            storage.increment_transcription_stat(
                is_video_note=is_video,
                user_id=message.from_user.id,
                display_name=_format_user_profile_label(message.from_user),
            )
            lang_gemini = gemini if result.key_used != "local" else None
            translate_target = await resolve_translation_target(result.text, prefs, lang_gemini)
            effective_engine = "flash_lite" if result.fallback_used else prefs.engine
            kb = build_result_actions(
                job_id,
                effective_engine,
                ui_lang=lang,
                translate_target_lang=translate_target,
            )
            await tracker.cleanup()
            await send_chunked_result(message, result, reply_markup=kb, ui_lang=lang)
        except Exception as exc:
            logger.exception("Ошибка обработки медиа")
            await tracker.cleanup()
            await message.reply(
                t(lang, "media_error", error=format_exc_brief(exc)),
                parse_mode=None,
            )

    @router.callback_query(F.data.startswith("act:"))
    async def cb_reprocess(callback: CallbackQuery, bot: Bot) -> None:
        if not callback.data or not callback.message:
            return
        prefs = _prefs(callback.from_user.id)
        lang = normalize_ui_lang(prefs.ui_lang)

        _, job_id, action = callback.data.split(":", 2)
        job = storage.get_audio_job(job_id)
        if not job or job.user_id != callback.from_user.id:
            await callback.answer(t(lang, "reprocess_not_found"), show_alert=True)
            return

        if action == "txt":
            if not job.last_text or not job.last_text.strip():
                await callback.answer(t(lang, "reprocess_no_text_export"), show_alert=True)
                return
            lang_suffix = (
                job.mime_type.split(":", 1)[1]
                if job.mime_type.startswith("video/youtube:")
                else None
            )
            source_title = job.source_title
            if not source_title and job.mime_type.startswith("video/youtube"):
                yt_match = extract_youtube_url(job.file_id)
                if yt_match is not None:
                    meta = await fetch_youtube_metadata_async(
                        yt_match[0],
                        proxy_url=config.gemini_proxy,
                    )
                    source_title = format_youtube_filename_stem(meta.channel_name, meta.title) or None
                    if source_title:
                        storage.update_job_source_title(job_id, source_title)
            filename, payload = build_youtube_txt_payload(
                text=job.last_text,
                source_url=job.file_id,
                lang_suffix=lang_suffix,
                fallback_id=f"transcript_{job.job_id}",
                source_title=source_title,
            )
            doc = BufferedInputFile(payload, filename=filename)
            try:
                await callback.message.answer_document(
                    doc,
                    caption=t(
                        lang,
                        "yt_txt_caption",
                        chars=_format_char_count(len(job.last_text.strip())),
                    ),
                    disable_notification=True,
                    parse_mode=None,
                )
                await callback.answer(t(lang, "yt_txt_sent_toast"))
            except Exception as exc:
                logger.exception("Ошибка отправки txt-файла")
                await callback.answer(
                    t(lang, "reprocess_error", error=format_exc_brief(exc))[:180],
                    show_alert=True,
                )
            return

        if action.startswith("tr:"):
            if not job.last_text:
                await callback.answer(t(lang, "reprocess_no_text"), show_alert=True)
                return
            target_code = normalize_translate_lang(action.split(":", 1)[1])
            await callback.answer(t(lang, "reprocess_starting"))
            tracker = StatusTracker(bot, callback.message.chat.id)
            await tracker.start()
            try:
                await tracker.emit(
                    t(
                        lang,
                        "reprocess_translate_status",
                        target=translate_lang_info(target_code).label,
                    )
                )
                result = await gemini.translate_text(
                    transcript_text=job.last_text,
                    target_lang=target_code,
                    flash_selection=prefs.flash_model,
                    on_status=tracker.emit,
                    ui_lang=lang,
                )
                reply_kb: InlineKeyboardMarkup | None = None
                if job.mime_type.startswith("video/youtube"):
                    tr_job_id = storage.create_audio_job(
                        user_id=callback.from_user.id,
                        file_id=job.file_id,
                        mime_type=f"video/youtube:{target_code}",
                        is_video_note=True,
                        duration_sec=None,
                        last_text=result.text,
                        file_size=0,
                        chat_id=callback.message.chat.id,
                        message_id=callback.message.message_id,
                        source_title=job.source_title,
                    )
                    reply_kb = build_result_actions(
                        tr_job_id,
                        "youtube_txt_only",
                        ui_lang=lang,
                    )
                await tracker.cleanup()
                await send_chunked_result(
                    callback.message,
                    result,
                    reply_markup=reply_kb,
                    ui_lang=lang,
                )
            except Exception as exc:
                logger.exception("Ошибка перевода текста")
                await tracker.cleanup()
                await callback.message.reply(
                    t(lang, "reprocess_error", error=format_exc_brief(exc)),
                    parse_mode=None,
                )
            return

        await callback.answer(t(lang, "reprocess_starting"))
        tracker = StatusTracker(bot, callback.message.chat.id)
        await tracker.start()

        try:
            if action == "summary" and job.last_text:
                await tracker.emit(t(lang, "reprocess_summary_status"))
                result = await gemini.summarize_text(
                    job.last_text,
                    flash_selection=prefs.flash_model,
                    on_status=tracker.emit,
                    ui_lang=lang,
                )
                await tracker.cleanup()
                await send_chunked_result(callback.message, result, ui_lang=lang)
                return

            if action == "yt_direct" and job.mime_type == "video/youtube":
                await tracker.emit(t(lang, "yt_direct_status"))
                result = await gemini.transcribe_youtube_direct(
                    youtube_url=job.file_id,
                    flash_selection=prefs.flash_model,
                    on_status=tracker.emit,
                    with_summary=False,
                    ui_lang=lang,
                )
                storage.update_job_text(job_id, result.text)
                translate_target = await resolve_translation_target(result.text, prefs, gemini)
                kb = build_result_actions(
                    job_id,
                    "youtube_direct",
                    ui_lang=lang,
                    translate_target_lang=translate_target,
                )
                await tracker.cleanup()
                await send_chunked_result(callback.message, result, reply_markup=kb, ui_lang=lang)
                return

            media_bytes, effective_mime, effective_is_video = await _download_media_for_engine(
                bot=bot,
                file_id=job.file_id,
                mime_type=job.mime_type,
                is_video=job.is_video_note,
                file_size=job.file_size,
                chat_id=job.chat_id,
                message_id=job.message_id,
                on_status=tracker.emit,
                ui_lang=lang,
                redownload=True,
            )

            engine_map = {
                "flash": "flash_lite",
                "smart": "transcribe_smart",
                "diarize": "transcribe_diarize",
                "summary": "flash_summary",
            }
            target_engine = engine_map.get(action, "flash_lite")
            allow_fb = action != "smart"
            result = await run_engine(
                gemini=gemini,
                engine=target_engine,
                flash_model=prefs.flash_model,
                media_bytes=media_bytes,
                mime_type=effective_mime,
                is_video_note=effective_is_video,
                on_status=tracker.emit,
                allow_fallback=allow_fb,
                ignore_cooldown=True,
                ui_lang=lang,
                tinyasr=tinyasr,
            )
            storage.update_job_text(job_id, result.text)
            lang_gemini = gemini if result.key_used != "local" else None
            translate_target = await resolve_translation_target(result.text, prefs, lang_gemini)
            effective_engine = "flash_lite" if result.fallback_used else target_engine
            kb = build_result_actions(
                job_id,
                effective_engine,
                ui_lang=lang,
                translate_target_lang=translate_target,
            )
            await tracker.cleanup()
            await send_chunked_result(callback.message, result, reply_markup=kb, ui_lang=lang)
        except Exception as exc:
            logger.exception("Ошибка повторной обработки")
            await tracker.cleanup()
            await callback.message.reply(
                t(lang, "reprocess_error", error=format_exc_brief(exc)),
                parse_mode=None,
            )

    # --- Транскрибация YouTube-ссылок (субтитры + Flash-Lite -> откат на прямой Gemini API) ---

    async def _handle_youtube_link(
        message: Message,
        bot: Bot,
        video_id: str,
        canonical_url: str,
    ) -> None:
        if not message.from_user:
            return
        prefs = _prefs(message.from_user.id)
        lang = normalize_ui_lang(prefs.ui_lang)
        with_summary = prefs.engine == "flash_summary"

        tracker = StatusTracker(bot, message.chat.id)
        await tracker.start()

        try:
            await tracker.emit(t(lang, "yt_fetching_subtitles"))
            yt_sub, yt_meta = await asyncio.gather(
                fetch_youtube_transcript_async(
                    video_id=video_id,
                    proxy_url=config.gemini_proxy,
                    preferred_langs=(prefs.translate_lang, lang, "ru", "en"),
                ),
                fetch_youtube_metadata_async(
                    video_id=video_id,
                    proxy_url=config.gemini_proxy,
                ),
            )
            source_title = format_youtube_filename_stem(yt_meta.channel_name, yt_meta.title) or None

            if yt_sub.text:
                logger.info(
                    "YouTube %s: получены субтитры (lang=%s, generated=%s, chars=%d)",
                    video_id,
                    yt_sub.language_code or "?",
                    yt_sub.is_generated,
                    len(yt_sub.text),
                )
                result = await gemini.proofread_subtitles(
                    raw_text=yt_sub.text,
                    flash_selection=prefs.flash_model,
                    on_status=tracker.emit,
                    ui_lang=lang,
                    with_summary=with_summary,
                )
                used_engine = "youtube_subtitles"
            else:
                logger.info(
                    "YouTube %s: субтитры недоступны (%s) — автоматический откат на Gemini API",
                    video_id,
                    yt_sub.error or "unavailable",
                )
                await tracker.emit(t(lang, "yt_fallback_direct"))
                result = await gemini.transcribe_youtube_direct(
                    youtube_url=canonical_url,
                    flash_selection=prefs.flash_model,
                    on_status=tracker.emit,
                    with_summary=with_summary,
                    ui_lang=lang,
                )
                used_engine = "youtube_direct"

            job_id = storage.create_audio_job(
                user_id=message.from_user.id,
                file_id=canonical_url,
                mime_type="video/youtube",
                is_video_note=True,
                duration_sec=None,
                last_text=result.text,
                file_size=0,
                chat_id=message.chat.id,
                message_id=message.message_id,
                source_title=source_title,
            )
            storage.increment_transcription_stat(
                is_video_note=True,
                user_id=message.from_user.id,
                display_name=_format_user_profile_label(message.from_user),
            )
            translate_target = await resolve_translation_target(result.text, prefs, gemini)
            kb = build_result_actions(
                job_id,
                used_engine,
                ui_lang=lang,
                translate_target_lang=translate_target,
            )
            await tracker.cleanup()
            await send_chunked_result(message, result, reply_markup=kb, ui_lang=lang)
        except Exception as exc:
            logger.exception("Ошибка обработки YouTube-ссылки")
            await tracker.cleanup()
            await message.reply(
                t(lang, "yt_error", error=format_exc_brief(exc)),
                parse_mode=None,
            )

    # --- Интерактивный текстовый ввод для админа (/users, /vocab) и ссылки YouTube ---

    @router.message(F.text)
    async def handle_text_message(message: Message, bot: Bot) -> None:
        if not message.from_user or not message.text:
            return

        if _is_admin(message.from_user.id):
            mode = pending_admin_input.pop(message.from_user.id, None)
            if mode:
                lang = _lang(message.from_user.id)
                if mode == "add_user":
                    await _apply_add_user(message, message.text)
                    text, kb = build_users_menu(
                        config,
                        storage.list_dynamic_users(),
                        page=0,
                        last_undo=storage.get_latest_deleted_user_undo(),
                        ui_lang=lang,
                    )
                    await message.answer(text, reply_markup=kb, parse_mode=None)
                elif mode == "del_user_index":
                    done = await _apply_del_user_by_index(message, message.text, interactive=True)
                    if not done:
                        pending_admin_input[message.from_user.id] = "del_user_index"
                        return
                    text, kb = build_users_menu(
                        config,
                        storage.list_dynamic_users(),
                        page=0,
                        last_undo=storage.get_latest_deleted_user_undo(),
                        ui_lang=lang,
                    )
                    await message.answer(text, reply_markup=kb, parse_mode=None)
                elif mode == "add_vocab":
                    await _apply_vocab_add(message, message.text)
                    text, kb = build_vocab_menu(storage.list_vocabulary(), ui_lang=lang)
                    await message.answer(text, reply_markup=kb, parse_mode=None)
                elif mode == "del_vocab":
                    await _apply_vocab_del(message, message.text)
                    text, kb = build_vocab_menu(storage.list_vocabulary(), ui_lang=lang)
                    await message.answer(text, reply_markup=kb, parse_mode=None)
                return

        yt_match = extract_youtube_url(message.text)
        if yt_match is not None:
            video_id, canonical_url = yt_match
            await _handle_youtube_link(message, bot, video_id, canonical_url)

    return router


def build_bot_defaults() -> DefaultBotProperties:
    return DefaultBotProperties(disable_notification=True)


async def main() -> None:
    config = load_config()
    install_log_redaction(secrets=config.secret_values(), fmt=LOG_FORMAT)
    app_version = resolve_app_version(
        root_dir=Path(__file__).resolve().parent,
        state_file=config.db_path.parent / STATE_FILENAME,
    )
    storage = Storage(config.db_path)
    storage.seed_vocabulary(config.custom_vocabulary)
    if config.default_engine == "tinyasr_hybrid":
        migrated_users = storage.migrate_all_users_to_engine("tinyasr_hybrid")
        if migrated_users > 0:
            logger.info(
                "Однократная миграция пользователей на режим tinyasr_hybrid: обновлено %d",
                migrated_users,
            )
    gemini = GeminiHybridClient(config, vocab_provider=storage.list_vocabulary)
    mtproto = MtprotoMediaDownloader(config)
    tinyasr = TinyAsrClient(config)
    session = create_custom_session(proxy_url=config.telegram_proxy, timeout=60.0)
    bot = Bot(
        token=config.bot_token,
        session=session,
        default=build_bot_defaults(),
    )
    dp = Dispatcher()

    access_mw = AccessMiddleware(config, storage)
    dp.message.middleware(access_mw)
    dp.callback_query.middleware(access_mw)
    dp.include_router(
        create_router(config, storage, gemini, mtproto=mtproto, app_version=app_version, tinyasr=tinyasr)
    )

    try:
        await bot.set_my_commands(build_bot_commands(ui_lang="ru", is_admin=False))
        saved_langs = storage.list_user_ui_languages()

        # Персональные меню команд для админов и пользователей с выбранным английским интерфейсом
        chats_to_sync = set(config.admin_ids) | {
            uid for uid, lang in saved_langs.items() if normalize_ui_lang(lang) != "ru"
        }
        for uid in chats_to_sync:
            lang = normalize_ui_lang(saved_langs.get(uid, "ru"))
            try:
                await bot.set_my_commands(
                    build_bot_commands(ui_lang=lang, is_admin=uid in config.admin_ids),
                    scope=BotCommandScopeChat(chat_id=uid),
                )
            except Exception as exc:
                logger.debug("Не удалось выставить меню команд для %s: %s", uid, exc)

        logger.info(
            "Запуск voice_decoding_bot ver.%s (%s) | ID из .env: %d | ID в БД: %d | резервный ключ: %s | MTProto (>20 МБ): %s | TinyASR: %s | режим: %s",
            app_version.version,
            app_version.date,
            len(config.allowed_ids),
            len(storage.list_dynamic_users()),
            "да" if config.gemini_api_key_reserve else "нет",
            "да" if config.has_mtproto else "нет",
            f"да ({tinyasr.supported_languages_count()} яз.)" if tinyasr.is_available() else "нет",
            config.default_engine,
        )
        await dp.start_polling(bot)
    finally:
        await mtproto.close()
        await gemini.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())