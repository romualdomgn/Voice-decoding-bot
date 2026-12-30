from __future__ import annotations

from dataclasses import dataclass
import re

DEFAULT_UI_LANG = "ru"
DEFAULT_TRANSLATE_LANG = "ru"


@dataclass(frozen=True)
class UiLanguage:
    code: str
    label: str


@dataclass(frozen=True)
class TranslateLanguage:
    code: str
    label: str
    prompt_name: str
    button_label: str


TRANSLATE_LANGUAGES: tuple[TranslateLanguage, ...] = (
    TranslateLanguage(
        code="ru",
        label="🇷🇺 Русский",
        prompt_name="Russian",
        button_label="🌐 Перевести на русский язык",
    ),
    TranslateLanguage(
        code="en",
        label="🇬🇧 English",
        prompt_name="English",
        button_label="🌐 Translate into English",
    ),
    TranslateLanguage(
        code="fr",
        label="🇫🇷 Français",
        prompt_name="French",
        button_label="🌐 Traduire en français",
    ),
    TranslateLanguage(
        code="de",
        label="🇩🇪 Deutsch",
        prompt_name="German",
        button_label="🌐 Ins Deutsche übersetzen",
    ),
    TranslateLanguage(
        code="it",
        label="🇮🇹 Italiano",
        prompt_name="Italian",
        button_label="🌐 Traduci in italiano",
    ),
    TranslateLanguage(
        code="es",
        label="🇪🇸 Español",
        prompt_name="Spanish",
        button_label="🌐 Traducir al español",
    ),
    TranslateLanguage(
        code="pt",
        label="🇵🇹 Português",
        prompt_name="Portuguese",
        button_label="🌐 Traduzir para português",
    ),
    TranslateLanguage(
        code="hi",
        label="🇮🇳 हिन्दी (Hindi)",
        prompt_name="Hindi",
        button_label="🌐 हिंदी में अनुवाद करें",
    ),
    TranslateLanguage(
        code="zh",
        label="🇨🇳 中文 (Chinese)",
        prompt_name="Simplified Chinese",
        button_label="🌐 翻译成中文",
    ),
    TranslateLanguage(
        code="ja",
        label="🇯🇵 日本語 (Japanese)",
        prompt_name="Japanese",
        button_label="🌐 日本語に翻訳",
    ),
)
TRANSLATE_LANG_MAP: dict[str, TranslateLanguage] = {item.code: item for item in TRANSLATE_LANGUAGES}

UI_LANGUAGES: tuple[UiLanguage, ...] = tuple(
    UiLanguage(code=item.code, label=item.label) for item in TRANSLATE_LANGUAGES
)
UI_LANG_MAP: dict[str, UiLanguage] = {item.code: item for item in UI_LANGUAGES}

LATIN_TRANSLATE_LANGS = frozenset({"en", "fr", "de", "it", "es", "pt"})


def normalize_ui_lang(code: str | None) -> str:
    val = (code or "").strip().lower()
    if val in UI_LANG_MAP:
        return val
    prefix = val.split("-", 1)[0].split("_", 1)[0]
    if prefix in UI_LANG_MAP:
        return prefix
    return DEFAULT_UI_LANG


def normalize_translate_lang(code: str | None) -> str:
    val = (code or "").strip().lower()
    if val in TRANSLATE_LANG_MAP:
        return val
    prefix = val.split("-", 1)[0].split("_", 1)[0]
    if prefix in TRANSLATE_LANG_MAP:
        return prefix
    return DEFAULT_TRANSLATE_LANG


def ui_lang_label(code: str | None) -> str:
    return UI_LANG_MAP[normalize_ui_lang(code)].label


def translate_lang_info(code: str | None) -> TranslateLanguage:
    return TRANSLATE_LANG_MAP[normalize_translate_lang(code)]


def translate_button_label(target_lang: str) -> str:
    """Название кнопки перевода на самом языке перевода."""
    return translate_lang_info(target_lang).button_label


ENGINE_LABELS_BY_LANG: dict[str, dict[str, str]] = {
    "ru": {
        "tinyasr_hybrid": "🤖 TinyASR + Flash / Lite (Гибрид)",
        "transcribe_smart": "🎙️ Transcribe 3.5 (Smart)",
        "transcribe_verbatim": "📝 Transcribe 3.5 (Дословно)",
        "transcribe_diarize": "👥 Transcribe 3.5 (По спикерам)",
        "flash_lite": "⚡ Flash-Lite (быстро, текст)",
        "flash_summary": "📋 Flash-Lite + Саммари",
    },
    "en": {
        "tinyasr_hybrid": "🤖 TinyASR + Flash / Lite (Hybrid)",
        "transcribe_smart": "🎙️ Transcribe 3.5 (Smart)",
        "transcribe_verbatim": "📝 Transcribe 3.5 (Verbatim)",
        "transcribe_diarize": "👥 Transcribe 3.5 (By speakers)",
        "flash_lite": "⚡ Flash-Lite (fast, text)",
        "flash_summary": "📋 Flash-Lite + Summary",
    },
}


def engine_label(lang: str, engine: str) -> str:
    norm = normalize_ui_lang(lang)
    return ENGINE_LABELS_BY_LANG[norm].get(engine, engine)


STRINGS: dict[str, dict[str, str]] = {
    "ru": {
        # Главная клавиатура
        "kb_model": "⚙️ Модель / Режим",
        "kb_status": "📊 Статус",
        "kb_settings": "🌐 Настройки",
        "kb_manual": "📖 Руководство пользователя",
        "kb_about": "ℹ️ О приложении",
        # Команды Telegram
        "cmd_start_desc": "Запуск и справка",
        "cmd_model_desc": "Выбор режима (TinyASR / Transcribe 3.5 / Flash-Lite)",
        "cmd_settings_desc": "Язык бота и язык перевода",
        "cmd_status_desc": "Текущие настройки и статус",
        "cmd_manual_desc": "Руководство пользователя",
        "cmd_about_desc": "О приложении",
        "cmd_users_desc": "Управление пользователями (админ)",
        "cmd_vocab_desc": "Словарь терминов (админ)",
        # /start
        "start_text": (
            "Перешлите мне голосовое сообщение, аудиофайл, видео-«кружочек», обычное видео "
            "или ссылку на YouTube — я расшифрую его в текст.\n"
            "Если запись на иностранном языке, под расшифровкой автоматически появится кнопка "
            "встроенного переводчика на выбранный вами язык.\n\n"
            "Текущий режим: {engine}\n"
            "Язык перевода: {translate_lang}\n"
            "Переключить движок: /model\n"
            "Язык бота и перевода: /settings\n"
            "Руководство пользователя: /manual\n"
            "О приложении: /about{admin_extra}"
        ),
        "start_admin_extra": "\nАдмин-команды: /users, /vocab",
        # Доступ и заявки
        "unauth_cb": "🔒 Доступ ограничен. Обратитесь к администратору.",
        "unauth_sent": "Запрос на доступ уже отправлен администратору — после одобрения бот пришлёт сообщение.",
        "unauth_contact": "Если вам нужен доступ, свяжитесь с администратором и передайте ему ваш Telegram ID.",
        "unauth_body": (
            "🔒 Доступ к боту ограничен.\n\n"
            "Этот бот закрытый и работает только для пользователей из разрешённого списка.\n"
            "{action_line}{id_block}"
        ),
        "unauth_id_block": "\n\nВаш Telegram ID: {user_id}",
        "req_title": "🔔 Запрос доступа к боту",
        "req_name": "• Имя: {name}",
        "req_approve_btn": "✅ Одобрить доступ",
        "req_deny_btn": "❌ Отклонить",
        "req_already_allowed": "ℹ️ Пользователь {user_id} уже имеет доступ к боту.",
        "req_already_allowed_toast": "Пользователь уже имеет доступ",
        "req_already_allowed_manage": "ℹ️ Пользователь {user_id} уже имеет доступ (управление через /users).",
        "req_approved_card": (
            "✅ Доступ одобрен\n\n"
            "• Номер: №{num}\n"
            "• Telegram ID: {user_id}\n"
            "• Имя: {name}"
        ),
        "req_approved_toast": "Доступ для {user_id} одобрен",
        "req_approved_welcome": (
            "✅ Администратор одобрил вам доступ к боту!\n\n"
            "Перешлите мне голосовое сообщение, аудиофайл, видео-«кружочек», обычное видео "
            "или ссылку на YouTube — я расшифрую его в текст. Для записей на иностранном языке "
            "доступен встроенный переводчик (/settings)."
        ),
        "req_denied_card": "❌ Запрос на доступ отклонён\n\n• Telegram ID: {user_id}{user_line}",
        "req_denied_user_line": "\n• Пользователь: {note}",
        "req_denied_toast": "Запрос отклонён",
        # Общие админские / ошибки
        "admin_only": "⛔ Команда доступна только администратору.",
        "admin_only_alert": "⛔ Только для администратора.",
        "invalid_id": "Некорректный ID",
        "invalid_data": "Некорректные данные",
        "not_specified": "не указано",
        "none_word": "нет",
        "yes_word": "да",
        "no_word": "нет",
        "cancel_btn": "❌ Отмена",
        "back_btn": "◀️ Назад",
        "action_cancelled": "Действие отменено.",
        "cancelled_toast": "Отменено",
        # /settings
        "settings_text": (
            "🌐 Настройки языка\n\n"
            "• Язык бота: {ui_lang}\n"
            "• Язык перевода: {translate_lang}\n\n"
            "Если язык расшифрованного текста отличается от выбранного языка перевода, "
            "под расшифровкой появится кнопка быстрого перевода."
        ),
        "settings_ui_btn": "🗣️ Язык бота: {ui_lang}",
        "settings_tr_btn": "🌐 Язык перевода: {translate_lang}",
        "settings_ui_menu_text": (
            "🗣️ Выбор языка интерфейса бота\n\n"
            "Текущий язык: {ui_lang}"
        ),
        "settings_tr_menu_text": (
            "🌐 Выбор языка перевода расшифровок\n\n"
            "Текущий язык перевода: {translate_lang}"
        ),
        "settings_ui_updated_toast": "Язык бота: {ui_lang}",
        "settings_ui_updated_msg": "✅ Язык бота изменён на {ui_lang}.",
        "settings_tr_updated_toast": "Язык перевода: {translate_lang}",
        # /status
        "status_stats_header": "📈 Статистика транскрибаций:",
        "status_total": "• Всего сообщений: {total}",
        "status_audio": "• Аудио / голосовые: {audio}",
        "status_video": "• Видео («кружочки»): {video}",
        "status_users_count": "• Количество пользователей бота — {count}",
        "status_bot_header": "📊 Статус бота",
        "status_mode": "• Режим: {engine}",
        "status_fallback_label": "Резерв Flash-Lite",
        "status_flash_label": "Flash-Lite выбор",
        "status_chain": "• Цепочка Flash / Lite: {chain}",
        "status_vocab": "• Словарь терминов: {count} слов",
        "status_admin_header": "🔐 Админ-инфо:",
        "status_allowed_ids": "• Разрешено ID: {total} (из .env: {env_count}, добавлено в боте: {dyn_count}, админов: {admin_count})",
        "status_reserve_key": "• Резервный Gemini API key: {status}",
        "status_mtproto": "• MTProto (>20 МБ): {status}",
        "status_tinyasr": "• TinyASR (локально): {status}",
        "status_tinyasr_ready": "активен ({langs} яз.)",
        "status_tinyasr_off": "недоступен",
        "status_reserve_set": "настроен",
        "status_reserve_unset": "не задан",
        "status_tg_proxy": "• Telegram proxy: {value}",
        "status_tg_direct": "нет (прямой IPv4)",
        "status_gemini_proxy": "• Gemini proxy: {value}",
        "status_cooldown": "• Cooldown моделей: {value}",
        "status_manage_hint": "• Управление: /users (пользователи), /vocab (словарь терминов)",
        # /model
        "model_menu_text": (
            "⚙️ Настройки расшифровки\n\n"
            "Активный режим: {engine}\n"
            "Резерв Flash-Lite: {flash_model}\n"
            "В гибридном режиме: локальный TinyASR → вычитка в gemini-3.5-flash (резерв Flash-Lite; при сбое LLM — текст TinyASR), а при сбое TinyASR — Transcribe 3.5.\n\n"
            "Выберите движок по умолчанию для новых голосовых и кружочков:"
        ),
        "model_pick_flash_btn": "🔧 Выбрать версию Flash/Lite",
        "model_flash_title": "🔧 Выбор модели Gemini (для режимов Flash-Lite и Саммари)",
        "model_flash_current": "Текущая: {flash_model}",
        "model_auto_lite_btn": "⚡ Auto (новейшая Flash-Lite) Fast",
        "model_auto_btn": "⚡ Auto (новейшая Flash/Lite)",
        "model_refresh_btn": "🔄 Обновить список",
        "model_modes_btn": "◀️ Режимы",
        "model_unknown_mode": "Неизвестный режим",
        "model_mode_selected": "Выбран режим: {engine}",
        "model_list_refreshed": "Список моделей обновлён",
        "model_selected_toast": "Выбрано: {selected}",
        "model_picked_toast": "Модель: {selected}",
        "model_list_outdated": "Список устарел, нажмите 🔄 Обновить",
        # /users
        "users_title": "👥 Управление пользователями",
        "users_env_admins": "👑 Админы (.env): {value}",
        "users_env_users": "👤 Пользователи (.env): {value}",
        "users_added_header": "➕ Добавленные через бота ({count}):",
        "users_empty_item": "• пока никого не добавлено",
        "users_add_btn": "➕ Добавить пользователя по ID",
        "users_del_btn": "🗑️ Удалить пользователя",
        "users_stats_btn": "📊 Статистика",
        "users_undo_btn": "↩️ Отменить удаление",
        "users_add_prompt": (
            "Отправьте Telegram ID нового пользователя (можно с именем/заметкой через пробел, например:\n"
            "123456789 Иван)"
        ),
        "users_already_admin": "ℹ️ Пользователь {user_id} уже является администратором (.env).",
        "users_already_env": "ℹ️ Пользователь {user_id} уже есть в USER_TELEGRAM_ID (.env).",
        "users_added_ok": (
            "✅ Новый пользователь добавлен и сразу получил доступ к боту:\n"
            "• Номер: №{num}\n"
            "• Telegram ID: {user_id}\n"
            "• Имя: {name}"
        ),
        "users_already_in_list": (
            "ℹ️ Пользователь уже в списке:\n"
            "• Номер: №{num}\n"
            "• Telegram ID: {user_id}\n"
            "• Имя: {name}"
        ),
        "users_del_id_hint": "⚠️ Укажите числовой Telegram ID или порядковый номер (например: №5).",
        "users_del_env_blocked": "⚠️ Пользователь {user_id} задан в .env — его можно убрать только редактированием файла .env.",
        "users_del_by_id_ok": (
            "✅ Пользователь удалён из доступа:\n"
            "• Telegram ID: {user_id}\n"
            "• Имя: {name}"
        ),
        "users_del_not_found": "ℹ️ Пользователь {user_id} не найден среди добавленных через бота.",
        "users_del_list_empty": "ℹ️ Список добавленных пользователей пуст.",
        "users_del_list_empty_toast": "Список добавленных пользователей пуст",
        "users_del_prompt": (
            "Укажите порядковый номер пользователя из списка «Добавленные через бота» "
            "(от 1 до {count}, например: 5 или №5)."
        ),
        "users_del_idx_not_found": (
            "⚠️ Пользователь с номером №{idx} не найден. В списке сейчас {count} "
            "пользовател(я/ей) — укажите номер от 1 до {count}."
        ),
        "users_del_by_idx_ok": (
            "✅ Пользователь удалён из доступа:\n"
            "• Номер: №{idx}\n"
            "• Telegram ID: {user_id}\n"
            "• Имя: {name}"
        ),
        "users_menu_outdated": "Меню устарело — откройте /users заново",
        "users_undo_expired": "Удаление уже отменено или устарело.",
        "users_undo_restored": (
            "↩️ Удаление отменено — пользователь восстановлен:\n"
            "• Номер: №{num}\n"
            "• Telegram ID: {user_id}\n"
            "• Имя: {name}"
        ),
        "users_undo_toast": "Пользователь {user_id} восстановлен",
        "users_stats_title": "📊 Статистика по пользователям",
        "users_stats_active": "• Активных пользователей: {count}",
        "users_stats_totals": "• Всего транскрибаций: {total} (аудио: {audio}, видео: {video})",
        "users_stats_row": "{idx}. {label}: всего {total} (аудио: {audio}, видео: {video})",
        "users_stats_empty": "• данных пока нет",
        "users_stats_removed_tag": " (удалён)",
        "users_stats_refresh_btn": "🔄 Обновить",
        "users_stats_back_btn": "◀️ Пользователи",
        # /vocab
        "vocab_title": "📖 Словарь терминов ({count}/{max_terms})",
        "vocab_desc": "Используется в TinyASR + Flash/Lite (Гибрид), Gemini 3.5 Transcribe (Smart / Дословно) и Flash-Lite.",
        "vocab_empty_status": "Статус: словарь пока пуст.",
        "vocab_limit_warn": "⚠️ Рекомендуется до 100 терминов для максимальной точности распознавания.",
        "vocab_quick_cmds": (
            "Быстрые команды:\n"
            "• /vocab add ММК, ЛПЦ-11, Флогистон\n"
            "• /vocab del ЛПЦ-11\n"
            "• /vocab export — скачать список (.txt)\n"
            "• /vocab clear"
        ),
        "vocab_add_btn": "➕ Добавить термины",
        "vocab_del_btn": "➖ Удалить текстом",
        "vocab_export_btn": "📄 Скачать список (.txt)",
        "vocab_clear_btn": "🗑️ Очистить словарь",
        "vocab_add_prompt": (
            "Отправьте термины для добавления в словарь через запятую или каждый с новой строки.\n"
            "Пример: ММК, ЛПЦ-11, Флогистон, Docker Compose"
        ),
        "vocab_del_prompt": "Отправьте термины для удаления из словаря через запятую или каждый с новой строки.",
        "vocab_add_empty": "⚠️ Укажите хотя бы один термин (через запятую или с новой строки).",
        "vocab_del_empty": "⚠️ Укажите термины для удаления (через запятую или с новой строки).",
        "vocab_added": "✅ Добавлено ({count}): {items}",
        "vocab_existed": "ℹ️ Уже были в словаре ({count}): {items}",
        "vocab_skipped": "⚠️ Не добавлено из-за лимита {max_terms} ({count}): {items}",
        "vocab_total": "Всего в словаре: {count} слов.",
        "vocab_removed": "✅ Удалено ({count}): {items}",
        "vocab_not_found": "ℹ️ Не найдено ({count}): {items}",
        "vocab_remaining": "Осталось в словаре: {count} слов.",
        "vocab_export_empty": "ℹ️ Словарь пуст — выгружать нечего.",
        "vocab_export_empty_toast": "Словарь пуст",
        "vocab_export_caption": "📖 Словарь терминов ({count} шт.)",
        "vocab_export_sent_toast": "Файл отправлен",
        "vocab_cleared": "🗑️ Словарь очищен (удалено терминов: {count}).",
        "vocab_clear_ask": "⚠️ Удалить все термины из словаря?",
        "vocab_clear_confirm_btn": "✅ Да, очистить",
        "vocab_clear_toast": "Удалено терминов: {count}",
        # Кнопки под результатом и обработка медиа
        "act_flash_btn": "⚡ Flash-Lite",
        "act_smart_btn": "🎙️ Transcribe Smart",
        "act_diarize_btn": "👥 По спикерам",
        "act_summary_btn": "📋 Саммари",
        "act_yt_direct_btn": "🎬 Через Gemini (видео)",
        "act_yt_txt_btn": "📄 Скачать текст как .txt файл",
        "yt_txt_caption": "📄 Текст расшифровки ({chars} симв.)",
        "yt_txt_sent_toast": "Файл .txt отправлен",
        "reprocess_no_text_export": "Нет сохранённого текста для выгрузки в файл.",
        "media_too_large": "⚠️ Файл больше 20 МБ — стандартный Telegram Bot API не позволяет скачать его боту.",
        "media_too_large_mtproto": "⚠️ Файл превышает максимально допустимый размер ({max_mb} МБ).",
        "media_downloading": "📥 Скачиваю аудио из Telegram...",
        "mtproto_downloading": "📥 Скачиваю большой файл через MTProto...",
        "mtproto_downloading_mb": "📥 Скачиваю большой файл ({size_mb} МБ) через MTProto...",
        "mtproto_progress": "📥 Скачиваю файл: {pct}% ({rec_mb} / {tot_mb} МБ)...",
        "mtproto_progress_unknown": "📥 Скачиваю файл: {rec_mb} МБ...",
        "mtproto_extracting": "🎬 Извлекаю аудиодорожку через ffmpeg...",
        # YouTube-ссылки
        "yt_fetching_subtitles": "📺 Ищу субтитры YouTube...",
        "yt_proofread_single": "✨ Вычитываю субтитры через Flash-Lite...",
        "yt_proofread_chunk": "✨ Вычитываю субтитры (часть {part}/{total})...",
        "yt_fallback_direct": "⚠️ Субтитры недоступны — расшифровываю видео напрямую через Gemini...",
        "yt_direct_status": "🎬 Расшифровываю YouTube-видео напрямую через Gemini...",
        "yt_error": "❌ Не удалось расшифровать YouTube-видео:\n{error}",
        # /manual и /about
        "manual_text": (
            "📖 Руководство пользователя\n\n"
            "1. Что можно отправлять\n"
            "• Голосовые сообщения и аудиофайлы (MP3, OGG, M4A, WAV и др.)\n"
            "• Видео-«кружочки»\n"
            "• Обычные видеофайлы (включая крупные файлы свыше 20 МБ — бот сам извлечёт аудиодорожку)\n"
            "• Ссылки на публичные видео YouTube (youtube.com, youtu.be, Shorts) — бот получает субтитры и аккуратно вычитывает текст через Flash-Lite (исправляет пунктуацию, абзацы и ошибки автосубтитров), а при отсутствии субтитров автоматически расшифровывает видео напрямую через Gemini API без скачивания на сервер\n\n"
            "2. Режимы расшифровки (/model или «⚙️ Модель / Режим»)\n"
            "• 🤖 TinyASR + Flash / Lite (Гибрид) — режим по умолчанию: локальная расшифровка речи на сервере через TinyASR, затем обязательная вычитка омофонов, пунктуации и сверка терминов через gemini-3.5-flash (при недоступности — автоматический переход на Flash-Lite). Если LLM недоступна, бот сразу отдаёт готовый текст TinyASR; если TinyASR не уверен в языке или произошёл сбой — автоматически подключается облачная Transcribe 3.5\n"
            "• 🎙️ Transcribe 3.5 (Smart) — облачная умная расшифровка: убирает слова-паразиты, заминки и оговорки, сохраняя точный смысл\n"
            "• 📝 Transcribe 3.5 (Дословно) — дословная расшифровка без редактирования\n"
            "• 👥 Transcribe 3.5 (По спикерам) — разделение диалога по репликам спикеров\n"
            "• ⚡ Flash-Lite — быстрая расшифровка с выбором версии модели или авторежима\n"
            "• 📋 Flash-Lite + Саммари — краткое резюме и полная расшифровка в одном ответе\n\n"
            "3. Быстрые кнопки под результатом\n"
            "После расшифровки можно в одно нажатие (без повторной пересылки файла или ссылки):\n"
            "• перерасшифровать запись другим движком (⚡ Flash-Lite / 🎙️ Transcribe Smart) или видео YouTube напрямую через Gemini (🎬 Через Gemini (видео));\n"
            "• разбить текст по спикерам (👥 По спикерам);\n"
            "• получить краткое резюме (📋 Саммари);\n"
            "• скачать расшифровку видео YouTube единым файлом .txt (📄 Скачать текст как .txt файл) — удобно для длинных подкастов, пересылки и анализа в LLM;\n"
            "• перевести текст — кнопка появляется автоматически, если язык речи отличается от выбранного языка перевода.\n"
            "Кнопки активны в течение 7 дней.\n\n"
            "4. Язык бота и переводчик (/settings или «🌐 Настройки»)\n"
            "• Язык интерфейса бота и язык перевода: 10 языков (Русский, English, Français, Deutsch, Italiano, Español, Português, हिन्दी, 中文, 日本語) — настраиваются независимо друг от друга.\n\n"
            "5. Статистика (/status или «📊 Статус»)\n"
            "Показывает общее количество расшифрованных аудио- и видеосообщений и число пользователей бота."
        ),
        "about_text_html": (
            "ℹ️ <b>О приложении</b>\n\n"
            "Данный бот это приложение с открытым исходным кодом. "
            "Репозиторий находится по адресу "
            "<a href=\"https://github.com/romualdomgn/Voice-decoding-bot\">https://github.com/romualdomgn/Voice-decoding-bot</a>.\n\n"
            "Предложения по улучшению дизайна и юзабилити (UX/UI) направлять создателю и администратору бота "
            "<a href=\"https://t.me/litvinovroman\">@litvinovroman</a>.\n\n"
            "{version_footer}"
        ),
        "media_redownloading": "📥 Повторно загружаю аудио из Telegram...",
        "media_error": "❌ Не удалось расшифровать аудио:\n{error}",
        "reprocess_error": "❌ Ошибка обработки:\n{error}",
        "reprocess_not_found": "Запись не найдена или устарела (>7 дней).",
        "reprocess_starting": "Запускаю обработку...",
        "reprocess_summary_status": "📋 Формирую краткое саммари...",
        "reprocess_translate_status": "🌐 Перевожу текст ({target})...",
        "reprocess_no_text": "Нет сохранённого текста для перевода.",
        "empty_response": "(пустой ответ)",
        # Статусы GeminiClient
        "gemini_wait_1": "⏳ Жду ответ Gemini...",
        "gemini_wait_15": "⏳ Всё ещё жду ответ (15 с)...",
        "gemini_wait_35": "⏳ Обработка длинного аудио (35 с)...",
        "gemini_flash_req": "⚡ Запрос к {model}{key_hint}{suffix}...",
        "gemini_key_hint_reserve": " [резервный ключ]",
        "gemini_retry_suffix": " (повтор {attempt})",
        "gemini_retry_simple": " (повтор)",
        "gemini_ffmpeg": "🎬 Подготавливаю аудио через ffmpeg (WAV 16 кГц)...",
        "gemini_switch_reserve": "🔑 Основной ключ недоступен — пробую резервный API-ключ...",
        "gemini_tx_req": "🎙️ Расшифровка {model} ({mode}){key_hint}{suffix}...",
        "gemini_reencode_wav": "🔄 Перекодирую аудио в WAV 16 кГц и повторяю...",
        "gemini_tx_paused": "⚠️ Transcribe 3.5 временно на паузе — перехожу на Flash-Lite...",
        "gemini_tx_fallback": "⚠️ Transcribe 3.5 недоступна — переключаюсь на Flash-Lite...",
        "tinyasr_converting": "🎬 Подготавливаю аудио для TinyASR (WAV 16 кГц)...",
        "tinyasr_running": "🖥️ Расшифровываю локально через TinyASR...",
        "tinyasr_polishing": "✨ Вычитываю текст и сверяю словарь (gemini-3.5-flash / Flash-Lite)...",
        "tinyasr_fallback_cloud": "⚠️ TinyASR не смог распознать запись — переключаюсь на Transcribe 3.5...",
        "tinyasr_llm_fallback_raw": "⚠️ Gemini LLM недоступна — отправляю результат TinyASR...",
        "speaker_prefix": "Спикер",
    },
    "en": {
        # Main reply keyboard
        "kb_model": "⚙️ Model / Mode",
        "kb_status": "📊 Status",
        "kb_settings": "🌐 Settings",
        "kb_manual": "📖 User’s manual",
        "kb_about": "ℹ️ About app",
        # Telegram commands
        "cmd_start_desc": "Start & help",
        "cmd_model_desc": "Select mode (TinyASR / Transcribe 3.5 / Flash-Lite)",
        "cmd_settings_desc": "Bot & translation language",
        "cmd_status_desc": "Current status & statistics",
        "cmd_manual_desc": "User’s manual",
        "cmd_about_desc": "About app",
        "cmd_users_desc": "Manage users (admin)",
        "cmd_vocab_desc": "Custom vocabulary (admin)",
        # /start
        "start_text": (
            "Forward me a voice message, audio file, video note, regular video, "
            "or a YouTube link — I will transcribe it into text.\n"
            "If the recording is in a foreign language, a quick translate button into your chosen "
            "language will appear automatically below the transcript.\n\n"
            "Current mode: {engine}\n"
            "Translation language: {translate_lang}\n"
            "Switch engine: /model\n"
            "Bot & translation language: /settings\n"
            "User’s manual: /manual\n"
            "About app: /about{admin_extra}"
        ),
        "start_admin_extra": "\nAdmin commands: /users, /vocab",
        # Access & requests
        "unauth_cb": "🔒 Access restricted. Please contact the administrator.",
        "unauth_sent": "An access request has been sent to the administrator — the bot will notify you once approved.",
        "unauth_contact": "If you need access, please contact the administrator and share your Telegram ID.",
        "unauth_body": (
            "🔒 Access to this bot is restricted.\n\n"
            "This is a private bot available only to authorized users.\n"
            "{action_line}{id_block}"
        ),
        "unauth_id_block": "\n\nYour Telegram ID: {user_id}",
        "req_title": "🔔 Bot access request",
        "req_name": "• Name: {name}",
        "req_approve_btn": "✅ Approve access",
        "req_deny_btn": "❌ Deny",
        "req_already_allowed": "ℹ️ User {user_id} already has access to the bot.",
        "req_already_allowed_toast": "User already has access",
        "req_already_allowed_manage": "ℹ️ User {user_id} already has access (manage via /users).",
        "req_approved_card": (
            "✅ Access approved\n\n"
            "• Number: #{num}\n"
            "• Telegram ID: {user_id}\n"
            "• Name: {name}"
        ),
        "req_approved_toast": "Access approved for {user_id}",
        "req_approved_welcome": (
            "✅ The administrator has approved your access to the bot!\n\n"
            "Forward me a voice message, audio file, video note, regular video, or YouTube link — "
            "I will transcribe it into text. A built-in translator is available for foreign-language recordings (/settings)."
        ),
        "req_denied_card": "❌ Access request denied\n\n• Telegram ID: {user_id}{user_line}",
        "req_denied_user_line": "\n• User: {note}",
        "req_denied_toast": "Request denied",
        # Common admin / errors
        "admin_only": "⛔ This command is available to administrators only.",
        "admin_only_alert": "⛔ Administrators only.",
        "invalid_id": "Invalid ID",
        "invalid_data": "Invalid data",
        "not_specified": "not specified",
        "none_word": "none",
        "yes_word": "yes",
        "no_word": "no",
        "cancel_btn": "❌ Cancel",
        "back_btn": "◀️ Back",
        "action_cancelled": "Action cancelled.",
        "cancelled_toast": "Cancelled",
        # /settings
        "settings_text": (
            "🌐 Language Settings\n\n"
            "• Bot language: {ui_lang}\n"
            "• Translation language: {translate_lang}\n\n"
            "When transcribed text is in a different language than your translation language, "
            "a quick translate button will appear below the transcript."
        ),
        "settings_ui_btn": "🗣️ Bot language: {ui_lang}",
        "settings_tr_btn": "🌐 Translation language: {translate_lang}",
        "settings_ui_menu_text": (
            "🗣️ Select bot interface language\n\n"
            "Current language: {ui_lang}"
        ),
        "settings_tr_menu_text": (
            "🌐 Select transcript translation language\n\n"
            "Current translation language: {translate_lang}"
        ),
        "settings_ui_updated_toast": "Bot language: {ui_lang}",
        "settings_ui_updated_msg": "✅ Bot language switched to {ui_lang}.",
        "settings_tr_updated_toast": "Translation language: {translate_lang}",
        # /status
        "status_stats_header": "📈 Transcription Statistics:",
        "status_total": "• Total messages: {total}",
        "status_audio": "• Audio / voice: {audio}",
        "status_video": "• Video notes: {video}",
        "status_users_count": "• Total bot users — {count}",
        "status_bot_header": "📊 Bot Status",
        "status_mode": "• Mode: {engine}",
        "status_fallback_label": "Flash-Lite fallback",
        "status_flash_label": "Flash-Lite selection",
        "status_chain": "• Flash / Lite chain: {chain}",
        "status_vocab": "• Custom vocabulary: {count} terms",
        "status_admin_header": "🔐 Admin Info:",
        "status_allowed_ids": "• Allowed IDs: {total} (from .env: {env_count}, added in bot: {dyn_count}, admins: {admin_count})",
        "status_reserve_key": "• Reserve Gemini API key: {status}",
        "status_mtproto": "• MTProto (>20 MB): {status}",
        "status_tinyasr": "• TinyASR (local): {status}",
        "status_tinyasr_ready": "active ({langs} langs)",
        "status_tinyasr_off": "unavailable",
        "status_reserve_set": "configured",
        "status_reserve_unset": "not set",
        "status_tg_proxy": "• Telegram proxy: {value}",
        "status_tg_direct": "no (direct IPv4)",
        "status_gemini_proxy": "• Gemini proxy: {value}",
        "status_cooldown": "• Model cooldowns: {value}",
        "status_manage_hint": "• Management: /users (users), /vocab (vocabulary)",
        # /model
        "model_menu_text": (
            "⚙️ Transcription Settings\n\n"
            "Active mode: {engine}\n"
            "Flash-Lite fallback: {flash_model}\n"
            "In Hybrid mode: local TinyASR → proofreading via gemini-3.5-flash (fallback Flash-Lite; raw TinyASR text if LLM is unavailable), and Transcribe 3.5 if TinyASR fails.\n\n"
            "Choose the default engine for new voice messages and video notes:"
        ),
        "model_pick_flash_btn": "🔧 Choose Flash/Lite version",
        "model_flash_title": "🔧 Select Gemini model (for Flash-Lite and Summary modes)",
        "model_flash_current": "Current: {flash_model}",
        "model_auto_lite_btn": "⚡ Auto (latest Flash-Lite) Fast",
        "model_auto_btn": "⚡ Auto (latest Flash/Lite)",
        "model_refresh_btn": "🔄 Refresh list",
        "model_modes_btn": "◀️ Modes",
        "model_unknown_mode": "Unknown mode",
        "model_mode_selected": "Selected mode: {engine}",
        "model_list_refreshed": "Model list refreshed",
        "model_selected_toast": "Selected: {selected}",
        "model_picked_toast": "Model: {selected}",
        "model_list_outdated": "List is outdated, tap 🔄 Refresh",
        # /users
        "users_title": "👥 User Management",
        "users_env_admins": "👑 Admins (.env): {value}",
        "users_env_users": "👤 Users (.env): {value}",
        "users_added_header": "➕ Added via bot ({count}):",
        "users_empty_item": "• no users added yet",
        "users_add_btn": "➕ Add user by ID",
        "users_del_btn": "🗑️ Remove user",
        "users_stats_btn": "📊 Statistics",
        "users_undo_btn": "↩️ Undo removal",
        "users_add_prompt": (
            "Send the new user's Telegram ID (optionally followed by a name/note, e.g.:\n"
            "123456789 John)"
        ),
        "users_already_admin": "ℹ️ User {user_id} is already an administrator (.env).",
        "users_already_env": "ℹ️ User {user_id} is already in USER_TELEGRAM_ID (.env).",
        "users_added_ok": (
            "✅ New user added and granted immediate access:\n"
            "• Number: #{num}\n"
            "• Telegram ID: {user_id}\n"
            "• Name: {name}"
        ),
        "users_already_in_list": (
            "ℹ️ User is already in the list:\n"
            "• Number: #{num}\n"
            "• Telegram ID: {user_id}\n"
            "• Name: {name}"
        ),
        "users_del_id_hint": "⚠️ Specify a numeric Telegram ID or list number (e.g. #5).",
        "users_del_env_blocked": "⚠️ User {user_id} is defined in .env and can only be removed by editing .env.",
        "users_del_by_id_ok": (
            "✅ User removed from access:\n"
            "• Telegram ID: {user_id}\n"
            "• Name: {name}"
        ),
        "users_del_not_found": "ℹ️ User {user_id} was not found among users added via bot.",
        "users_del_list_empty": "ℹ️ The list of bot-added users is empty.",
        "users_del_list_empty_toast": "User list is empty",
        "users_del_prompt": (
            "Send the user's list number from «Added via bot» "
            "(from 1 to {count}, e.g. 5 or #5)."
        ),
        "users_del_idx_not_found": (
            "⚠️ User #{idx} not found. Currently there are {count} user(s) — "
            "enter a number from 1 to {count}."
        ),
        "users_del_by_idx_ok": (
            "✅ User removed from access:\n"
            "• Number: #{idx}\n"
            "• Telegram ID: {user_id}\n"
            "• Name: {name}"
        ),
        "users_menu_outdated": "Menu is outdated — open /users again",
        "users_undo_expired": "Removal has already been undone or expired.",
        "users_undo_restored": (
            "↩️ Removal undone — user restored:\n"
            "• Number: #{num}\n"
            "• Telegram ID: {user_id}\n"
            "• Name: {name}"
        ),
        "users_undo_toast": "User {user_id} restored",
        "users_stats_title": "📊 Per-User Statistics",
        "users_stats_active": "• Active users: {count}",
        "users_stats_totals": "• Total transcriptions: {total} (audio: {audio}, video: {video})",
        "users_stats_row": "{idx}. {label}: total {total} (audio: {audio}, video: {video})",
        "users_stats_empty": "• no data yet",
        "users_stats_removed_tag": " (removed)",
        "users_stats_refresh_btn": "🔄 Refresh",
        "users_stats_back_btn": "◀️ Users",
        # /vocab
        "vocab_title": "📖 Custom Vocabulary ({count}/{max_terms})",
        "vocab_desc": "Used in TinyASR + Flash/Lite (Hybrid), Gemini 3.5 Transcribe (Smart / Verbatim), and Flash-Lite.",
        "vocab_empty_status": "Status: vocabulary is currently empty.",
        "vocab_limit_warn": "⚠️ Up to 100 terms is recommended for best recognition accuracy.",
        "vocab_quick_cmds": (
            "Quick commands:\n"
            "• /vocab add Term1, Term2, Term3\n"
            "• /vocab del Term2\n"
            "• /vocab export — download list (.txt)\n"
            "• /vocab clear"
        ),
        "vocab_add_btn": "➕ Add terms",
        "vocab_del_btn": "➖ Remove by text",
        "vocab_export_btn": "📄 Download list (.txt)",
        "vocab_clear_btn": "🗑️ Clear vocabulary",
        "vocab_add_prompt": (
            "Send terms to add, separated by commas or new lines.\n"
            "Example: MMK, Docker Compose, aiogram"
        ),
        "vocab_del_prompt": "Send terms to remove, separated by commas or new lines.",
        "vocab_add_empty": "⚠️ Specify at least one term (comma- or newline-separated).",
        "vocab_del_empty": "⚠️ Specify terms to remove (comma- or newline-separated).",
        "vocab_added": "✅ Added ({count}): {items}",
        "vocab_existed": "ℹ️ Already in vocabulary ({count}): {items}",
        "vocab_skipped": "⚠️ Skipped due to {max_terms} limit ({count}): {items}",
        "vocab_total": "Total in vocabulary: {count} terms.",
        "vocab_removed": "✅ Removed ({count}): {items}",
        "vocab_not_found": "ℹ️ Not found ({count}): {items}",
        "vocab_remaining": "Remaining in vocabulary: {count} terms.",
        "vocab_export_empty": "ℹ️ Vocabulary is empty — nothing to export.",
        "vocab_export_empty_toast": "Vocabulary is empty",
        "vocab_export_caption": "📖 Custom vocabulary ({count} terms)",
        "vocab_export_sent_toast": "File sent",
        "vocab_cleared": "🗑️ Vocabulary cleared (removed: {count}).",
        "vocab_clear_ask": "⚠️ Delete all terms from the vocabulary?",
        "vocab_clear_confirm_btn": "✅ Yes, clear",
        "vocab_clear_toast": "Removed terms: {count}",
        # Result buttons & media handling
        "act_flash_btn": "⚡ Flash-Lite",
        "act_smart_btn": "🎙️ Transcribe Smart",
        "act_diarize_btn": "👥 By speakers",
        "act_summary_btn": "📋 Summary",
        "act_yt_direct_btn": "🎬 Direct Gemini",
        "act_yt_txt_btn": "📄 Download text as .txt file",
        "yt_txt_caption": "📄 Transcript text ({chars} chars)",
        "yt_txt_sent_toast": ".txt file sent",
        "reprocess_no_text_export": "No saved transcript text to export.",
        "media_too_large": "⚠️ File exceeds 20 MB — Telegram Bot API does not allow downloading files larger than 20 MB.",
        "media_too_large_mtproto": "⚠️ File exceeds the maximum allowed size ({max_mb} MB).",
        "media_downloading": "📥 Downloading audio from Telegram...",
        "mtproto_downloading": "📥 Downloading large file via MTProto...",
        "mtproto_downloading_mb": "📥 Downloading large file ({size_mb} MB) via MTProto...",
        "mtproto_progress": "📥 Downloading file: {pct}% ({rec_mb} / {tot_mb} MB)...",
        "mtproto_progress_unknown": "📥 Downloading file: {rec_mb} MB...",
        "mtproto_extracting": "🎬 Extracting audio track via ffmpeg...",
        # YouTube links
        "yt_fetching_subtitles": "📺 Fetching YouTube subtitles...",
        "yt_proofread_single": "✨ Proofreading subtitles with Flash-Lite...",
        "yt_proofread_chunk": "✨ Proofreading subtitles (part {part}/{total})...",
        "yt_fallback_direct": "⚠️ Subtitles unavailable — transcribing video directly via Gemini...",
        "yt_direct_status": "🎬 Transcribing YouTube video directly via Gemini...",
        "yt_error": "❌ Failed to transcribe YouTube video:\n{error}",
        # /manual & /about
        "manual_text": (
            "📖 User’s manual\n\n"
            "1. Supported media\n"
            "• Voice messages and audio files (MP3, OGG, M4A, WAV, etc.)\n"
            "• Video notes\n"
            "• Regular video files (including large files over 20 MB — the bot extracts the audio track automatically)\n"
            "• Public YouTube video links (youtube.com, youtu.be, Shorts) — the bot fetches subtitles and proofreads them with Flash-Lite (restoring punctuation, paragraphs, and fixing auto-caption typos), or automatically falls back to direct Gemini API transcription when subtitles are unavailable (no server downloads)\n\n"
            "2. Transcription modes (/model or «⚙️ Model / Mode»)\n"
            "• 🤖 TinyASR + Flash / Lite (Hybrid) — default mode: local on-server speech recognition via TinyASR, followed by mandatory proofreading of homophones, punctuation, and terminology via gemini-3.5-flash (automatically falling back to Flash-Lite if unavailable). If LLM is unavailable, the bot returns the ready TinyASR transcript; if TinyASR has low language confidence or fails, it automatically switches to cloud Transcribe 3.5\n"
            "• 🎙️ Transcribe 3.5 (Smart) — cloud smart mode: removes filler words and stumbles while preserving the exact meaning\n"
            "• 📝 Transcribe 3.5 (Verbatim) — word-for-word transcription without editing\n"
            "• 👥 Transcribe 3.5 (By speakers) — splits dialogue by speaker turns\n"
            "• ⚡ Flash-Lite — fast transcription with selectable model version or auto mode\n"
            "• 📋 Flash-Lite + Summary — concise summary and full transcript in one reply\n\n"
            "3. Quick actions below each transcript\n"
            "With one tap (without forwarding the file or link again), you can:\n"
            "• re-transcribe using another engine (⚡ Flash-Lite / 🎙️ Transcribe Smart) or re-transcribe a YouTube video directly via Gemini (🎬 Direct Gemini);\n"
            "• split by speakers (👥 By speakers);\n"
            "• generate a concise summary (📋 Summary);\n"
            "• download a YouTube transcript as a single .txt file (📄 Download text as .txt file) — handy for long podcasts, sharing, or feeding into an LLM;\n"
            "• translate the text — the button appears automatically when the detected language differs from your translation language.\n"
            "Action buttons remain active for 7 days.\n\n"
            "4. Bot language & translator (/settings or «🌐 Settings»)\n"
            "• Bot interface language & translation language: 10 languages (Русский, English, Français, Deutsch, Italiano, Español, Português, हिन्दी, 中文, 日本語) — set independently from each other.\n\n"
            "5. Statistics (/status or «📊 Status»)\n"
            "Shows total transcribed audio and video messages and the total number of bot users."
        ),
        "about_text_html": (
            "ℹ️ <b>About app</b>\n\n"
            "This bot is an open-source application. "
            "The repository is located at "
            "<a href=\"https://github.com/romualdomgn/Voice-decoding-bot\">https://github.com/romualdomgn/Voice-decoding-bot</a>.\n\n"
            "Send suggestions for improving design and usability (UX/UI) to the bot creator and administrator "
            "<a href=\"https://t.me/litvinovroman\">@litvinovroman</a>.\n\n"
            "{version_footer}"
        ),
        "media_redownloading": "📥 Re-downloading audio from Telegram...",
        "media_error": "❌ Failed to transcribe audio:\n{error}",
        "reprocess_error": "❌ Processing error:\n{error}",
        "reprocess_not_found": "Record not found or expired (>7 days).",
        "reprocess_starting": "Starting processing...",
        "reprocess_summary_status": "📋 Generating summary...",
        "reprocess_translate_status": "🌐 Translating text ({target})...",
        "reprocess_no_text": "No saved transcript text to translate.",
        "empty_response": "(empty response)",
        # GeminiClient statuses
        "gemini_wait_1": "⏳ Waiting for Gemini response...",
        "gemini_wait_15": "⏳ Still waiting for response (15 s)...",
        "gemini_wait_35": "⏳ Processing long audio (35 s)...",
        "gemini_flash_req": "⚡ Requesting {model}{key_hint}{suffix}...",
        "gemini_key_hint_reserve": " [reserve key]",
        "gemini_retry_suffix": " (retry {attempt})",
        "gemini_retry_simple": " (retry)",
        "gemini_ffmpeg": "🎬 Preparing audio via ffmpeg (WAV 16 kHz)...",
        "gemini_switch_reserve": "🔑 Primary key unavailable — trying reserve API key...",
        "gemini_tx_req": "🎙️ Transcribing with {model} ({mode}){key_hint}{suffix}...",
        "gemini_reencode_wav": "🔄 Re-encoding audio to WAV 16 kHz and retrying...",
        "gemini_tx_paused": "⚠️ Transcribe 3.5 temporarily paused — switching to Flash-Lite...",
        "gemini_tx_fallback": "⚠️ Transcribe 3.5 unavailable — switching to Flash-Lite...",
        "tinyasr_converting": "🎬 Preparing audio for TinyASR (16 kHz WAV)...",
        "tinyasr_running": "🖥️ Transcribing locally with TinyASR...",
        "tinyasr_polishing": "✨ Proofreading text and checking vocabulary (gemini-3.5-flash / Flash-Lite)...",
        "tinyasr_fallback_cloud": "⚠️ TinyASR could not transcribe the audio — switching to Transcribe 3.5...",
        "tinyasr_llm_fallback_raw": "⚠️ Gemini LLM unavailable — returning local TinyASR transcript...",
        "speaker_prefix": "Speaker",
    },
}


from i18n_locales import EXTRA_ENGINE_LABELS_BY_LANG, EXTRA_STRINGS

ENGINE_LABELS_BY_LANG.update(EXTRA_ENGINE_LABELS_BY_LANG)
STRINGS.update(EXTRA_STRINGS)


def t(lang: str, key: str, **kwargs: object) -> str:
    norm = normalize_ui_lang(lang)
    lang_map = STRINGS.get(norm) or STRINGS[DEFAULT_UI_LANG]
    template = lang_map.get(key) or STRINGS["en"].get(key) or STRINGS[DEFAULT_UI_LANG][key]
    return template.format(**kwargs) if kwargs else template


# --- Определение языка расшифрованного текста ---

_SPEAKER_LINE_RE = re.compile(r"^(?:Спикер|Speaker|Intervenant|Sprecher|Relatore|Hablante|Falante|वक्ता|说话人|話者)\s+\d+\s*:\s*$", re.IGNORECASE | re.MULTILINE)
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿŒœß]+")
_UKRAINIAN_CHARS = frozenset("іїєґІЇЄҐ")

_LATIN_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        {
            "the", "and", "is", "are", "was", "were", "to", "of", "in", "that", "it",
            "for", "on", "with", "as", "this", "have", "has", "not", "but", "you",
            "we", "they", "from", "will", "would", "can", "about", "there", "what",
            "when", "just", "like", "know", "your", "our", "their", "hello", "thanks",
        }
    ),
    "de": frozenset(
        {
            "der", "die", "das", "und", "ist", "nicht", "ich", "sie", "wir", "ein",
            "eine", "mit", "auf", "für", "auch", "aber", "noch", "sind", "haben",
            "wird", "kann", "oder", "wenn", "doch", "schon", "hier", "über", "sehr",
            "danke", "bitte", "hallo", "guten", "heute", "morgen", "wie", "was",
        }
    ),
    "it": frozenset(
        {
            "che", "non", "per", "una", "sono", "con", "del", "della", "anche",
            "questo", "questa", "come", "tutto", "fatto", "molto", "quando", "ciao",
            "grazie", "buongiorno", "essere", "hanno", "degli", "nella", "siamo",
            "perché", "quindi", "dove", "sempre", "bene", "oggi", "domani",
        }
    ),
    "es": frozenset(
        {
            "que", "los", "las", "por", "para", "con", "una", "como", "pero", "más",
            "esto", "esta", "todo", "muy", "hola", "gracias", "buenos", "donde",
            "cuando", "porque", "también", "tengo", "estoy", "están", "hacer",
            "puede", "ahora", "aquí", "hoy", "mañana", "bien", "entonces",
        }
    ),
    "pt": frozenset(
        {
            "que", "não", "para", "com", "uma", "como", "mas", "mais", "isso",
            "está", "estão", "tudo", "muito", "olá", "obrigado", "obrigada",
            "também", "tenho", "fazer", "pode", "agora", "aqui", "hoje", "amanhã",
            "então", "você", "vocês", "pelo", "pela", "nosso", "nossa", "onde",
        }
    ),
    "fr": frozenset(
        {
            "les", "des", "est", "pas", "une", "que", "pour", "dans", "avec", "sur",
            "mais", "nous", "vous", "tout", "très", "bonjour", "merci", "aussi",
            "cette", "sont", "être", "avoir", "fait", "bien", "alors", "donc",
        }
    ),
}


def strip_speaker_labels(text: str) -> str:
    return _SPEAKER_LINE_RE.sub("", text or "").strip()


def detect_language_heuristic(text: str) -> tuple[str | None, bool]:
    """
    Быстрое определение языка текста без обращения к API.
    Возвращает (lang_code, is_confident):
      - lang_code: ISO-код ('ru', 'uk', 'hi', 'ja', 'zh', 'en', 'de', 'it', 'es', 'pt', 'fr', 'latin') или None
      - is_confident: True, если язык определён с высокой уверенностью и дополнительная проверка через LLM не нужна.
    """
    cleaned = strip_speaker_labels(text)
    if not cleaned:
        return None, False

    cyrillic = 0
    latin = 0
    devanagari = 0
    kana = 0
    cjk = 0
    other_alpha = 0
    has_ukrainian = False

    for ch in cleaned:
        code = ord(ch)
        if 0x0400 <= code <= 0x04FF:
            cyrillic += 1
            if ch in _UKRAINIAN_CHARS:
                has_ukrainian = True
        elif (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A) or (0x00C0 <= code <= 0x024F):
            latin += 1
        elif 0x0900 <= code <= 0x097F:
            devanagari += 1
        elif (0x3040 <= code <= 0x30FF) or (0x31F0 <= code <= 0x31FF):
            kana += 1
        elif 0x4E00 <= code <= 0x9FFF:
            cjk += 1
        elif ch.isalpha():
            other_alpha += 1

    total_alpha = cyrillic + latin + devanagari + kana + cjk + other_alpha
    if total_alpha < 2:
        return None, False

    if devanagari / total_alpha >= 0.45:
        return "hi", True
    if kana > 0 and (kana + cjk) / total_alpha >= 0.35:
        return "ja", True
    if cjk / total_alpha >= 0.45:
        return "zh", True
    if cyrillic / total_alpha >= 0.45:
        if has_ukrainian:
            return "uk", True
        return "ru", True

    if latin / total_alpha >= 0.45:
        words = [w.lower() for w in _WORD_RE.findall(cleaned)]
        scores: dict[str, int] = {lang: 0 for lang in _LATIN_STOPWORDS}

        # Характерные диакритические маркеры
        lower_text = cleaned.lower()
        if "ß" in lower_text:
            scores["de"] += 3
        if any(ch in lower_text for ch in ("ä", "ö", "ü")):
            scores["de"] += 2
        if "ñ" in lower_text or "¿" in lower_text or "¡" in lower_text:
            scores["es"] += 3
        if "ã" in lower_text or "õ" in lower_text:
            scores["pt"] += 3
        if "œ" in lower_text:
            scores["fr"] += 3
        if any(ch in lower_text for ch in ("ê", "è", "ù")):
            scores["fr"] += 1

        for w in words:
            for lang, sw in _LATIN_STOPWORDS.items():
                if w in sw:
                    scores[lang] += 1

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_lang, top_score = ranked[0]
        second_score = ranked[1][1]

        if top_score >= 3 and (top_score - second_score) >= 2:
            return top_lang, True
        if top_score >= 1 and len(words) <= 4 and (top_score - second_score) >= 1:
            # Короткая фраза: есть кандидат, но уверенность невысокая — LLM уточнит при необходимости
            return top_lang, False
        return "latin", False

    return None, False


def needs_llm_language_check(
    text: str,
    target_lang: str,
    detected: str | None,
    is_confident: bool,
) -> bool:
    """
    Определяет, нужно ли уточнять язык через быстрый вызов Flash-Lite.
    Если письменность уже гарантированно отличается от target_lang (например, латиница при цели 'ru'),
    дополнительный запрос не требуется.
    """
    cleaned = strip_speaker_labels(text)
    if sum(1 for ch in cleaned if ch.isalpha()) < 2:
        return False

    norm_target = normalize_translate_lang(target_lang)
    if is_confident and detected is not None:
        return False

    # Латинский текст при не-латинском языке перевода (ru, hi, zh, ja) -> 100% другой язык
    if detected in (LATIN_TRANSLATE_LANGS | {"fr", "latin"}) and norm_target not in LATIN_TRANSLATE_LANGS:
        return False

    return True