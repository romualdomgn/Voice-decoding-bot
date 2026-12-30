# Voice Decoding Bot (`voice_decoding_bot`)

Гибридный Telegram-бот на Python 3.12 (`aiogram 3`, `Telethon`, `httpx`, `ffmpeg`, `youtube-transcript-api`, `SQLite WAL`, локальный **`TinyASR`**) для расшифровки голосовых сообщений (`voice`), аудиофайлов (`audio`), видео-«кружочков» (`video_note`), **обычных видео (`video`, включая файлы тяжелее 20 МБ до 2 ГБ)** и **ссылок на видео YouTube** через гибридную связку по умолчанию **TinyASR + Gemini 3.5 Flash / Flash-Lite + резерв Transcribe 3.5** (локальное распознавание на CPU сервера + обязательная вычитка и сверка словаря `/vocab` через `gemini-3.5-flash` с переходом на `Flash-Lite` и откатом на сырой текст `TinyASR` при сбое LLM, а при сбое самого `TinyASR` — автоматический переход на облачную `Gemini 3.5 Transcribe`), с резервным API-ключом (`GEMINI_API_KEY_RESERVE`) и встроенным переводчиком.

## Возможности

- **Гибридный движок (локальный TinyASR + облачный Gemini с резервным API-ключом):**
  - `🤖 TinyASR + Flash / Lite (Гибрид)` *(режим по умолчанию для новых пользователей; при первом запуске после обновления все существующие пользователи в SQLite однократно переводятся на него с сохранением возможности переключения в `/model`)*:
    1. **Локальная расшифровка (`TinyASR`):** `/opt/tinyasr/tinyasr_cli` на CPU сервера определяет язык (`tinylid`, 36 языковых кодов/вариантов на базе 10 моделей), отсекает тишину/шум (`Silero VAD`), расставляет пунктуацию и абзацы (`tinypar`), учитывает словарь `/vocab` (context biasing) и работает через очередь `asyncio.Semaphore(1)` (контроль пика RAM ~105 МиБ).
    2. **Обязательная текстовая вычитка (`gemini-3.5-flash` → `Flash-Lite`):** готовый текст (независимо от совпадения с языком перевода) вычитывается строго на языке оригинала для исправления омофонов, регистра брендов и строгой сверки терминов `/vocab`. Сначала запрашивается `gemini-3.5-flash` (основной → резервный API-ключ); если модель недоступна (`429`/`403`/`404`/`5xx`/таймаут), она ставится на cooldown и бот автоматически переключается на цепочку `Flash-Lite` (`gemini-3.5-flash-lite` и далее).
    3. **Многоуровневый откат:** если все LLM недоступны (нет квот, сети или ключей), бот сразу отдаёт в чат готовый текст после `TinyASR`; если сам `TinyASR` не нашёл речь, вернул низкую уверенность языка (`prob < TINYASR_MIN_LANG_PROB`) или завершился с ошибкой — аудио автоматически уходит в облачную цепочку `Gemini 3.5 Transcribe (Smart)` → `Flash-Lite`.
  - `🎙️ Transcribe 3.5 (Smart)` — специализированная облачная ASR-модель `gemini-3.5-transcribe` (Interactions API): высокая точность на русском и смешанной речи, автоматическое удаление слов-паразитов и оговорок, поддержка словаря терминов (`/vocab`).
  - `📝 Transcribe 3.5 (Дословно)` — дословная расшифровка (`verbatim`) со словарём терминов.
  - `👥 Transcribe 3.5 (По спикерам)` — дословная расшифровка с диаризацией (`diarization_mode="speaker"`) и форматированием диалога по репликам.
  - `⚡ Flash-Lite` — быстрая и экономичная расшифровка через `generateContent` (автоцепочки `auto_lite` / `auto`, фильтрация только линейки Flash/Flash-Lite без топовых `pro`/`ultra`/`Gemini 4` и графических моделей `image`/`nano-banana`, cooldown проблемных моделей).
  - `📋 Flash-Lite + Саммари` — краткое резюме и полная расшифровка в одном запросе.
- **Поддержка обычных видео (`video`) и файлов тяжелее 20 МБ (до 2 ГБ) через Telethon + `ffmpeg`:**
  - Файлы до 20 МБ скачиваются через стандартный Telegram Bot API (`aiogram`).
  - Файлы тяжелее 20 МБ (при заданных `TELEGRAM_API_ID` и `TELEGRAM_API_HASH`) автоматически скачиваются по MTProto (`Telethon`, авторизация строго по `TELEGRAM_BOT_TOKEN` без доступа к личному аккаунту) напрямую во временный файл на диске **максимальными чанками по 512 КБ в 4 параллельных потока** (`MTPROTO_DOWNLOAD_WORKERS`, с откатом на 1 поток 512 КБ и живым прогрессом в `StatusTracker`). В логах `journalctl` фиксируется реальная скорость загрузки (МБ/с) и активность C-ускорения `cryptg`.
  - `ffmpeg` сразу извлекает с диска лёгкую аудиодорожку (WAV 16 кГц mono до ~7,5 мин; MP3 64 кбит/с до ~38 мин; OGG Opus 24/16 кбит/с для записей свыше часа), после чего исходное тяжёлое видео мгновенно удаляется, не нагружая оперативную память VPS.
- **Расшифровка публичных видео YouTube по ссылке (без скачивания на диск VPS):**
  - Поддерживаются ссылки `youtube.com/watch`, `youtu.be/`, `youtube.com/shorts/`, `youtube.com/live/` и `youtube.com/embed/`.
  - **Основной путь (быстро и для длинных роликов):** модуль `youtube_utils.py` получает субтитры через `youtube-transcript-api` (с приоритетом субтитров на языке оригинала — ручных на языке речи, иначе оригинальных автосубтитров без подмены на сторонний перевод, с поддержкой `GEMINI_PROXY`), после чего `Gemini Flash-Lite` вычитывает текст с учётом словаря `/vocab` — восстанавливает пунктуацию, абзацы и исправляет опечатки автосубтитров (длинные ролики автоматически разбиваются на части по 10 000 символов без обрезки ответа).
  - **Автоматический откат (fallback):** если субтитры отключены или недоступны, бот автоматически передаёт ссылку напрямую в Gemini API (`fileData.fileUri`) через уже настроенный `GEMINI_PROXY` и резервный ключ `GEMINI_API_KEY_RESERVE`.
  - Под результатом доступны кнопки `📋 Саммари`, `🎬 Через Gemini (видео)` (для повторной расшифровки напрямую, если субтитры не устроили), **`📄 Скачать текст как .txt файл`** / **`📄 Download text as .txt file`** (выгружает полный текст единым UTF-8 файлом вида `Имя канала - Название видео.txt` со ссылкой на ролик — название автоматически очищается от эмодзи, хэштегов и запрещённых спецсимволов, сокращается по границам слов до безопасной длины для Windows/macOS/Linux/iOS, а при недоступности метаданных откатывается на `youtube_<video_id>.txt`) и автоматическая кнопка перевода из `/settings` (переведённый текст YouTube также можно скачать в `Имя канала - Название видео_<lang>.txt`).
- **Перевод расшифрованного текста и раздел `/settings` (кнопка `🌐 Настройки` / `🌐 Settings`):**
  - **По умолчанию:** язык бота — **Русский**, язык перевода — **Русский**.
  - **Язык интерфейса бота (10):** `🇷🇺 Русский`, `🇬🇧 English`, `🇫🇷 Français`, `🇩🇪 Deutsch`, `🇮🇹 Italiano`, `🇪🇸 Español`, `🇵🇹 Português`, `🇮🇳 हिन्दी (Hindi)`, `🇨🇳 中文 (Chinese)`, `🇯🇵 日本語 (Japanese)` — переключаются все сообщения, кнопки, нижняя клавиатура, меню команд `/` и статусы обработки.
  - **Язык перевода (10):** те же 10 языков (`Русский`, `English`, `Français`, `Deutsch`, `Italiano`, `Español`, `Português`, `हिन्दी (Hindi)`, `中文 (Chinese)`, `日本語 (Japanese)`) — задаётся независимо от языка интерфейса.
  - **Автоопределение языка расшифровки:** после каждой транскрибации бот определяет язык получившегося текста (быстрая эвристика + при неоднозначной латинице уточнение через Flash-Lite). Если язык текста отличается от языка перевода, под ответом появляется кнопка перевода **на самом языке перевода** (например, `🌐 Перевести на русский язык`, `🌐 Translate into English`).
- **Автоматическое резервирование API-ключа (`GEMINI_API_KEY_RESERVE`):**
  - При `HTTP 429` (лимит), ошибке ключа (`401`/`403`), `5xx` или таймауте на основном ключе `GEMINI_API_KEY` бот ставит связку `(ключ, модель)` на cooldown и мгновенно повторяет запрос через `GEMINI_API_KEY_RESERVE`.
  - Если `gemini-3.5-transcribe` недоступна на обоих ключах, срабатывает автоматический переход на цепочку `Gemini Flash-Lite`.
- **Управление пользователями из Telegram (`/users`, только для админа):**
  - Базовые списки задаются в `.env` (`ADMIN_TELEGRAM_ID`, `USER_TELEGRAM_ID`).
  - Кнопка `➕ Добавить пользователя по ID` добавляет пользователя и выводит его номер (`№`), Telegram ID и имя; кнопка `🗑️ Удалить пользователя` запрашивает порядковый номер (например, `5` или `№5`).
  - После удаления доступна кнопка `↩️ Отменить удаление` (в сообщении об удалении и в `/users` в течение 24 часов), восстанавливающая пользователя на его прежнюю позицию.
  - Кнопка `📊 Статистика` (`/users stats`) показывает рейтинг пользователей по убыванию общего числа транскрибаций (`аудио + видео`).
- **Редактирование словаря терминов из Telegram (`/vocab`, только для админа):**
  - Начальный список `CUSTOM_VOCABULARY` из `.env` однократно импортируется в SQLite при первом запуске; далее словарь редактируется прямо из Telegram (`/vocab add`, `/vocab del`, `/vocab export` в `vocabulary.txt`, `/vocab clear`).
- **Чистый и беззвучный вывод:** все исходящие сообщения и файлы бота отправляются с `disable_notification=True` через сессионный `silent_notification_middleware` (`network.py`) и `DefaultBotProperties(disable_notification=True)`, без технической приписки модели внизу текста.
- **Заглушка и заявки на доступ:** посторонние пользователи получают заглушку со своим Telegram ID, а админу приходит карточка с кнопками `✅ Одобрить доступ` / `❌ Отклонить`. После удаления пользователя история заявки сбрасывается, поэтому при повторной попытке входа админ снова получает запрос.
- **Защита секретов в логах (`journalctl`):** `SecretRedactingFormatter` (`log_security.py`) маскирует Telegram-токены, `TELEGRAM_API_HASH`, `GEMINI_API_KEY`, `GEMINI_API_KEY_RESERVE`, заголовки `x-goog-api-key` и пароли прокси в обычных логах и traceback; секретные поля `Config` скрыты через `repr=False`.
- **Ролевой `/status`:** обычные пользователи видят только блок `📈 Статистика транскрибаций` (всего, аудио, видео и «кружочки», количество пользователей бота); администраторы дополнительно видят `📊 Статус бота` и `🔐 Админ-инфо` (включая статус резервного ключа и MTProto >20 МБ).
- **Разделы «📖 Руководство пользователя» (`/manual`) и «ℹ️ О приложении» (`/about`):**
  - `📖 Руководство пользователя` / `📖 User’s manual` — краткая справка по всем возможностям бота для обычных пользователей (поддерживаемые медиа, режимы расшифровки, быстрые кнопки, переводчик, статистика).
  - `ℹ️ О приложении` / `ℹ️ About app` — информация об открытом исходном коде, ссылка на репозиторий GitHub, кликабельная ссылка на администратора `@litvinovroman` (`https://t.me/litvinovroman`) и строка `Last update dd.mm.yyyy, ver.1.7.X`.
  - **Автоматическое версионирование (`version_info.py`):** при каждом запуске бот вычисляет общий SHA-256 и дату последнего изменения (`mtime`) всех `.py`-файлов проекта и сверяет хеш с `data/.version_state.json` (прописан в `.gitignore`, совместим с `ProtectSystem=strict`). При изменении любого `.py`-файла номер сборки `1.7.<build>` увеличивается на `+1` и обновляется дата релиза; при перезапуске без правки кода версия и дата не меняются (некорректные даты архивов до 2000 года, например `01.01.1980`, автоматически игнорируются в пользу `ctime` файла).
- **Стабильный сетевой стек:** принудительный IPv4 (`socket.AF_INET`), DNS-кэш 300 с, Keep-Alive 120 с и поддержка SOCKS5/HTTP прокси (`rdns=False` для локального Cloudflare WARP) как в `aiogram`, так и в `Telethon`.

## Структура проекта

```text
/opt/voice_decoding_bot/
├── .env.example
├── .gitignore
├── .dockerignore
├── README.md
├── requirements.txt
├── config.py             # Загрузка .env, валидация ключей (Gemini + резервный + Telegram API ID/Hash)
├── log_security.py       # Маскирование токенов, API-ключей, API_HASH и паролей прокси в логах и traceback
├── network.py            # AiohttpSession (IPv4, DNS cache, Keep-Alive, SOCKS5 rdns=False, silent middleware)
├── mtproto_downloader.py # Ленивый Telethon-клиент для скачивания файлов >20 МБ (до 2 ГБ) + ffmpeg на диске
├── youtube_utils.py      # Парсинг YouTube-ссылок, получение субтитров (youtube-transcript-api), нарезка для вычитки и экспорт в .txt
├── audio_utils.py        # Извлечение аудио с диска/памяти через ffmpeg (WAV 16 кГц -> MP3 64k -> OGG Opus)
├── storage.py            # SQLite WAL (user_prefs, audio_jobs, user_stats, allowed_users, deleted_users_undo, access_requests, vocabulary, meta)
├── model_registry.py     # Динамический список Flash/Flash-Lite моделей Gemini, auto_lite/auto, цепочка вычитки (gemini-3.5-flash -> Flash-Lite), per-key cooldown
├── tinyasr_client.py     # Async-обёртка над /opt/tinyasr/tinyasr_cli (семафор 1 слот, JSONL-парсер, /vocab)
├── tinyasr/
│   └── tinyasr_cli.c     # Исходник C-утилиты поверх libtinyasr.a (tinylid + tinypar + context biasing)
├── gemini_client.py      # httpx REST-клиент: Primary/Reserve key failover, Transcribe 3.5, Flash-Lite, вычитка текста, перевод
├── i18n.py               # Каталог 10 языков интерфейса/перевода (по умолчанию RU), базовые локали RU/EN и автоопределение языка
├── i18n_locales.py       # Полные переводы интерфейса бота на 8 дополнительных языков (FR, DE, IT, ES, PT, HI, ZH, JA)
├── version_info.py       # Автоверсионирование (SHA-256 + mtime .py-файлов, data/.version_state.json)
├── main.py               # aiogram 3: AccessMiddleware, StatusTracker, /start, /model, /settings, /status, /manual, /about, /users, /vocab
├── tests/
│   └── test_bot.py       # Юнит-тесты
└── deploy/
    ├── voice-decoding-bot.service
    └── install.sh
```

## Настройка `.env`

Основные параметры:

- `TELEGRAM_BOT_TOKEN` — токен от `@BotFather`.
- `ADMIN_TELEGRAM_ID` — ID администратора (или несколько через запятую).
- `USER_TELEGRAM_ID` — базовые ID разрешённых пользователей через запятую.
- `TELEGRAM_API_ID` и `TELEGRAM_API_HASH` — опциональные ключи с `https://my.telegram.org` (раздел *API development tools*) для скачивания больших видео/аудио тяжелее 20 МБ через Telethon MTProto.
- `MAX_MTPROTO_DOWNLOAD_MB` — максимальный размер скачиваемого файла через MTProto (по умолчанию `2000`, т. е. 2 ГБ).
- `MTPROTO_DOWNLOAD_WORKERS` — число параллельных 512 КБ потоков скачивания MTProto (по умолчанию `4`, допустимо от `1` до `8`).
- `GEMINI_API_KEY` — основной ключ Google AI Studio.
- `GEMINI_API_KEY_RESERVE` — опциональный резервный ключ из другого проекта Google Cloud.
- `DEFAULT_ENGINE` — режим по умолчанию (по умолчанию `tinyasr_hybrid`; также доступны `transcribe_smart`, `transcribe_verbatim`, `transcribe_diarize`, `flash_lite`, `flash_summary`). При первом запуске с `tinyasr_hybrid` все ранее сохранённые пользователи в `user_prefs` однократно переводятся на `tinyasr_hybrid` (флаг `engine_migrated_tinyasr_hybrid_v1` в таблице `meta`).
- `TINYASR_ENABLED` — включение локального движка TinyASR (`true` / `false`, по умолчанию `true`).
- `TINYASR_BIN` — путь к скомпилированному бинарнику CLI (по умолчанию `/opt/tinyasr/tinyasr_cli`).
- `TINYASR_MODELS_DIR` — каталог с распакованными моделями `.tzf`, `silero_vad.onnx`, `tinylid.bin`, `tinypar.tpar` и `lang_map.tsv` (по умолчанию `/opt/tinyasr/models`).
- `TINYASR_BEAM` — ширина beam search (`0` — по умолчанию `beam=4`; `1` — быстрый greedy).
- `TINYASR_MIN_LANG_PROB` — минимальная уверенность автодетекта языка `tinylid` (по умолчанию `0.55`), ниже которой бот откатывается на облачный Gemini.
- `TINYASR_TIMEOUT_SECONDS` — таймаут локальной расшифровки одного файла в секундах (по умолчанию `300`).
- `GEMINI_MODELS` — `auto_lite` (по умолчанию), `auto` или конкретная модель Flash/Lite.
- `CUSTOM_VOCABULARY` — начальный словарь терминов через запятую (импортируется в SQLite при первом запуске).
- `TELEGRAM_PROXY` / `GEMINI_PROXY` — опциональный SOCKS5/HTTP прокси (например, `socks5://127.0.0.1:49000` для Cloudflare WARP).

> **Ускорение скачивания больших видео (опционально):** при желании можно дополнительно установить `./venv/bin/pip install cryptg` — тогда расшифровка MTProto-потока в Telethon будет выполняться на C вместо Python.

## Установка и обновление на Ubuntu VPS (`/opt/voice_decoding_bot`)

### Первичная установка

```bash
sudo mkdir -p /opt/voice_decoding_bot
sudo unzip -o /opt/voice_decoding_bot/voice_decoding_bot.zip -d /opt/voice_decoding_bot
cd /opt/voice_decoding_bot
sudo bash deploy/install.sh
sudo nano /opt/voice_decoding_bot/.env
```

### Обновление существующего бота

```bash
cd /opt/voice_decoding_bot
unzip -o /opt/voice_decoding_bot/voice_decoding_bot.zip -d /opt/voice_decoding_bot
rm -f /opt/voice_decoding_bot/voice_decoding_bot.zip

# Установить новые зависимости (telethon, python-socks, youtube-transcript-api, PySocks)
./venv/bin/pip install -r requirements.txt

# Проверить синтаксис и прогнать юнит-тесты
./venv/bin/python -m py_compile version_info.py youtube_utils.py i18n_locales.py i18n.py log_security.py config.py network.py audio_utils.py mtproto_downloader.py storage.py model_registry.py gemini_client.py tinyasr_client.py main.py
./venv/bin/python -m unittest discover -s tests -v

# Перезапустить сервис и проверить логи
systemctl restart voice-decoding-bot
systemctl status voice-decoding-bot --no-pager
journalctl -u voice-decoding-bot -n 30 --no-pager
```