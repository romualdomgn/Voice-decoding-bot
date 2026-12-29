#!/usr/bin/env bash
set -euo pipefail

BOT_NAME="voice_decoding_bot"
SERVICE_NAME="voice-decoding-bot"
BOT_USER="voice_decoding_bot_user"
APP_DIR="/opt/${BOT_NAME}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Запустите скрипт через sudo: sudo bash $0" >&2
  exit 1
fi

echo "==> [1/6] Проверка ffmpeg (нужен для видео, video_note и больших файлов в Gemini 3.5 Transcribe)..."
if ! command -v ffmpeg >/dev/null 2>&1; then
  apt-get update && apt-get install -y ffmpeg
fi

echo "==> [2/6] Проверка системного пользователя ${BOT_USER}..."
if ! id -u "${BOT_USER}" >/dev/null 2>&1; then
  useradd --system --no-create-home --shell /usr/sbin/nologin "${BOT_USER}"
fi

echo "==> [3/6] Подготовка каталогов ${APP_DIR} и ${APP_DIR}/data..."
mkdir -p "${APP_DIR}/data"
chown root:"${BOT_USER}" "${APP_DIR}"
chmod 750 "${APP_DIR}"
chown -R "${BOT_USER}:${BOT_USER}" "${APP_DIR}/data"
chmod 750 "${APP_DIR}/data"

echo "==> [4/6] Создание виртуального окружения и установка зависимостей..."
if [[ ! -d "${APP_DIR}/venv" ]]; then
  python3 -m venv "${APP_DIR}/venv"
fi
"${APP_DIR}/venv/bin/pip" install --upgrade pip
"${APP_DIR}/venv/bin/pip" install -r "${APP_DIR}/requirements.txt"

echo "==> [5/6] Подготовка .env..."
if [[ ! -f "${APP_DIR}/.env" ]]; then
  cp "${APP_DIR}/.env.example" "${APP_DIR}/.env"
  echo "    Создан ${APP_DIR}/.env из шаблона — заполните токены и Telegram ID!"
fi
chown root:"${BOT_USER}" "${APP_DIR}/.env"
chmod 640 "${APP_DIR}/.env"

echo "==> [6/6] Регистрация systemd-сервиса ${SERVICE_NAME}.service..."
install -m 644 "${APP_DIR}/deploy/${SERVICE_NAME}.service" "/etc/systemd/system/${SERVICE_NAME}.service"
systemctl daemon-reload
systemctl enable "${SERVICE_NAME}.service"

echo "==> Готово!"
echo "    1. Заполните ключи:   sudo nano ${APP_DIR}/.env"
echo "    2. Запустите сервис:  sudo systemctl restart ${SERVICE_NAME}"
echo "    3. Смотрите логи:     sudo journalctl -u ${SERVICE_NAME} -f"
